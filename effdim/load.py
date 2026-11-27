"""Loading of individual CSV feature views into validated train/test splits.

Design: ``ViewLoader`` (the reader/validator) delegates persistence to a
``ViewCache`` (Strategy-ish separation of "how to read" from "how to cache"),
so caching can be swapped or disabled without touching parsing logic.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "dataset" / "CSVs" / "Individual"
CACHE_DIR = REPO_ROOT / "data_cache"

ID_COLS = ["ID", "filename", "RG", "family"]

# Views whose feature matrix is a binary presence/absence indicator and is
# therefore stored/manipulated as a sparse matrix (see the exploratory data analysis).
SPARSE_VIEWS = frozenset({"imported_dll", "function_call", "3gram", "4gram", "5gram"})

# Virtual view: the four individual views hstacked. Column labels are prefixed
# "<subview>:<column>" so the block each column came from stays recoverable —
# P6.5 needs that to scale only the dense blocks and to apply a per-block
# min-family-support threshold.
COMBINED_VIEW = "combined4"
COMBINED_PARTS = ("header", "imported_dll", "function_call", "entropy")
COMBINED_SEP = ":"

# ID ranges (half-open) that define the family-and-time split, per the study protocol Sec 4.1.
TRAIN_GW_ID_RANGE = (10000, 11134)
TRAIN_RW_ID_RANGE = (20000, 21023)
TEST_GW_ID_RANGE = (12000, 12133)
TEST_RW_ID_RANGE = (22000, 22385)

EXPECTED_N_TRAIN_GW = 1134
EXPECTED_N_TRAIN_RW = 1023
EXPECTED_N_TEST_GW = 133
EXPECTED_N_TEST_RW = 385
EXPECTED_TRAIN_FAMILIES = frozenset(range(1, 26))
EXPECTED_TEST_FAMILIES = frozenset(range(26, 41))


@dataclass
class ViewData:
    """Train/test split for one feature view.

    Supports ``dict``-style ``__getitem__`` for the key set named in the
    project spec (``X_tr, X_te, y_tr, y_te, fam_tr, fam_te, cols, ids_tr,
    ids_te``), in addition to normal attribute access.
    """

    name: str
    X_tr: np.ndarray | sparse.csr_matrix
    X_te: np.ndarray | sparse.csr_matrix
    y_tr: np.ndarray
    y_te: np.ndarray
    fam_tr: np.ndarray
    fam_te: np.ndarray
    cols: np.ndarray
    ids_tr: np.ndarray
    ids_te: np.ndarray

    def __getitem__(self, key: str):
        return getattr(self, key)


def _in_range(ids: pd.Series, lo_hi: tuple[int, int]) -> pd.Series:
    lo, hi = lo_hi
    return (ids >= lo) & (ids < hi)


class SplitAssigner:
    """Derives train/test membership and binary labels from ``ID``, cross-checked against ``family``."""

    @staticmethod
    def assign(identity: pd.DataFrame) -> pd.Series:
        """Return a ``pd.Series`` of {'train', 'test'} aligned to ``identity``'s index."""
        ids = identity["ID"]
        is_train = (
            _in_range(ids, TRAIN_GW_ID_RANGE) | _in_range(ids, TRAIN_RW_ID_RANGE)
        )
        is_test = (
            _in_range(ids, TEST_GW_ID_RANGE) | _in_range(ids, TEST_RW_ID_RANGE)
        )
        unassigned = ~(is_train | is_test)
        if unassigned.any():
            bad_ids = ids[unassigned].tolist()
            raise ValueError(f"IDs outside all known train/test ranges: {bad_ids[:10]}...")
        if (is_train & is_test).any():
            raise ValueError("IDs matched both train and test ranges — overlapping ranges.")
        return pd.Series(np.where(is_train, "train", "test"), index=identity.index)

    @staticmethod
    def validate(identity: pd.DataFrame, split: pd.Series) -> None:
        """Cross-check ID-derived split against RG/family and assert expected counts."""
        rg = identity["RG"]
        fam = identity["family"]

        train_gw = ((split == "train") & (rg == 0)).sum()
        train_rw = ((split == "train") & (rg == 1)).sum()
        test_gw = ((split == "test") & (rg == 0)).sum()
        test_rw = ((split == "test") & (rg == 1)).sum()
        if (train_gw, train_rw, test_gw, test_rw) != (
            EXPECTED_N_TRAIN_GW,
            EXPECTED_N_TRAIN_RW,
            EXPECTED_N_TEST_GW,
            EXPECTED_N_TEST_RW,
        ):
            raise ValueError(
                "Split counts do not match spec: "
                f"got train_gw={train_gw}, train_rw={train_rw}, "
                f"test_gw={test_gw}, test_rw={test_rw}; expected "
                f"{EXPECTED_N_TRAIN_GW}, {EXPECTED_N_TRAIN_RW}, "
                f"{EXPECTED_N_TEST_GW}, {EXPECTED_N_TEST_RW}"
            )

        train_rw_fams = set(fam[(split == "train") & (rg == 1)].unique().tolist())
        test_rw_fams = set(fam[(split == "test") & (rg == 1)].unique().tolist())
        gw_fams = set(fam[rg == 0].unique().tolist())
        if not train_rw_fams <= EXPECTED_TRAIN_FAMILIES:
            raise ValueError(f"Train RW families outside 1..25: {train_rw_fams - EXPECTED_TRAIN_FAMILIES}")
        if not test_rw_fams <= EXPECTED_TEST_FAMILIES:
            raise ValueError(f"Test RW families outside 26..40: {test_rw_fams - EXPECTED_TEST_FAMILIES}")
        if train_rw_fams & test_rw_fams:
            raise ValueError(f"Train/test RW families overlap: {train_rw_fams & test_rw_fams}")
        if gw_fams != {0}:
            raise ValueError(f"Goodware family should be exactly {{0}}, got {gw_fams}")


class ViewCache:
    """Persists a loaded ``ViewData`` to ``data_cache/<name>/`` and reloads it."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = cache_dir

    def _view_dir(self, name: str) -> Path:
        return self.cache_dir / name

    def load(self, name: str) -> ViewData | None:
        view_dir = self._view_dir(name)
        meta_path = view_dir / "meta.npz"
        if not meta_path.exists():
            return None
        logger.info("Loading cached view '%s' from %s", name, view_dir)
        meta = np.load(meta_path, allow_pickle=True)
        if name in SPARSE_VIEWS:
            X_tr = sparse.load_npz(view_dir / "X_tr.npz")
            X_te = sparse.load_npz(view_dir / "X_te.npz")
        else:
            X_tr = np.load(view_dir / "X_tr.npy")
            X_te = np.load(view_dir / "X_te.npy")
        return ViewData(
            name=name,
            X_tr=X_tr,
            X_te=X_te,
            y_tr=meta["y_tr"],
            y_te=meta["y_te"],
            fam_tr=meta["fam_tr"],
            fam_te=meta["fam_te"],
            cols=meta["cols"],
            ids_tr=meta["ids_tr"],
            ids_te=meta["ids_te"],
        )

    def save(self, view: ViewData) -> None:
        view_dir = self._view_dir(view.name)
        view_dir.mkdir(parents=True, exist_ok=True)
        if view.name in SPARSE_VIEWS:
            sparse.save_npz(view_dir / "X_tr.npz", sparse.csr_matrix(view.X_tr))
            sparse.save_npz(view_dir / "X_te.npz", sparse.csr_matrix(view.X_te))
        else:
            np.save(view_dir / "X_tr.npy", view.X_tr)
            np.save(view_dir / "X_te.npy", view.X_te)
        np.savez_compressed(
            view_dir / "meta.npz",
            y_tr=view.y_tr,
            y_te=view.y_te,
            fam_tr=view.fam_tr,
            fam_te=view.fam_te,
            cols=view.cols,
            ids_tr=view.ids_tr,
            ids_te=view.ids_te,
        )
        logger.info("Cached view '%s' to %s", view.name, view_dir)


def check_int8_safe(feat: np.ndarray, name: str) -> np.ndarray:
    """Cast a sparse view to int8 only if every value fits.

    The 0/1 import views fit; the opcode n-gram views do not (raw 3-gram counts reach
    4,251,017 and 10.6% of cells exceed 127). Before Phase 16 the cast silently wrapped
    such counts. No published number used the n-gram views (they were outside the study);
    Phase 16 R8 reads them directly as float64 (experiments/rq3_opcode_batch.py).
    """
    if not np.all(np.mod(feat, 1) == 0):
        raise ValueError(f"view '{name}' is declared sparse but holds non-integer values")
    if feat.max() > np.iinfo(np.int8).max or feat.min() < np.iinfo(np.int8).min:
        raise ValueError(
            f"view '{name}' holds values outside int8 (max {feat.max():.0f}); the int8 sparse cache would clip them. "
            "Read the CSV directly as float64 (see experiments/rq3_opcode_batch.py)."
        )
    return feat.astype(np.int8)


class ViewLoader:
    """Reads one ``<name>.csv`` from ``dataset/CSVs/Individual/``, splits, and validates it."""

    def __init__(self, raw_dir: Path = RAW_DIR, cache: ViewCache | None = None) -> None:
        self.raw_dir = raw_dir
        self.cache = cache if cache is not None else ViewCache()

    def load(self, name: str, use_cache: bool = True) -> ViewData:
        if name == COMBINED_VIEW:
            return self.load_combined(use_cache=use_cache)

        if use_cache:
            cached = self.cache.load(name)
            if cached is not None:
                return cached

        csv_path = self.raw_dir / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"No raw CSV for view '{name}' at {csv_path}")
        logger.info("Reading raw CSV for view '%s' from %s", name, csv_path)
        df = pd.read_csv(csv_path)

        missing = [c for c in ID_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_path} missing identity columns: {missing}")

        identity = df[ID_COLS]
        split = SplitAssigner.assign(identity)
        SplitAssigner.validate(identity, split)

        feature_cols = [c for c in df.columns if c not in ID_COLS]
        is_sparse = name in SPARSE_VIEWS
        feat = df[feature_cols].to_numpy(dtype=np.float64)
        if is_sparse:
            feat = check_int8_safe(feat, name)

        tr_mask = (split == "train").to_numpy()
        te_mask = (split == "test").to_numpy()

        view = ViewData(
            name=name,
            X_tr=sparse.csr_matrix(feat[tr_mask]) if is_sparse else feat[tr_mask],
            X_te=sparse.csr_matrix(feat[te_mask]) if is_sparse else feat[te_mask],
            y_tr=df["RG"].to_numpy(dtype=np.int8)[tr_mask],
            y_te=df["RG"].to_numpy(dtype=np.int8)[te_mask],
            fam_tr=df["family"].to_numpy(dtype=np.int32)[tr_mask],
            fam_te=df["family"].to_numpy(dtype=np.int32)[te_mask],
            cols=np.asarray(feature_cols, dtype=object),
            ids_tr=df["ID"].to_numpy(dtype=np.int64)[tr_mask],
            ids_te=df["ID"].to_numpy(dtype=np.int64)[te_mask],
        )

        if use_cache:
            self.cache.save(view)
        return view

    def load_combined(self, parts: Sequence[str] = COMBINED_PARTS, use_cache: bool = True) -> ViewData:
        """Horizontally stack the individual views into the virtual 'combined4' view.

        Everything is stored sparse: the two binary views dominate the column
        count, and densifying 11 086 columns for 2 675 rows would cost ~240 MB per
        copy for no benefit. Values are left raw — scaling the dense blocks is a
        pipeline step, not a property of the data, because the scaler must be fit
        on the train fold only.

        Identity columns are checked for agreement across the parts, so a
        mismatch in row order between CSVs cannot silently misalign the stack.
        """
        views = [self.load(p, use_cache=use_cache) for p in parts]
        ref = views[0]
        for v in views[1:]:
            if not np.array_equal(v.ids_tr, ref.ids_tr) or not np.array_equal(v.ids_te, ref.ids_te):
                raise ValueError(f"row order differs between views '{ref.name}' and '{v.name}'")
            if not np.array_equal(v.y_tr, ref.y_tr) or not np.array_equal(v.fam_tr, ref.fam_tr):
                raise ValueError(f"labels/families differ between views '{ref.name}' and '{v.name}'")

        X_tr = sparse.hstack([sparse.csr_matrix(v.X_tr) for v in views], format="csr")
        X_te = sparse.hstack([sparse.csr_matrix(v.X_te) for v in views], format="csr")
        cols = np.concatenate([
            np.array([f"{v.name}{COMBINED_SEP}{c}" for c in v.cols], dtype=object) for v in views
        ])
        logger.info("Built '%s' from %s: %d columns", COMBINED_VIEW, list(parts), X_tr.shape[1])
        return ViewData(
            name=COMBINED_VIEW, X_tr=X_tr, X_te=X_te,
            y_tr=ref.y_tr, y_te=ref.y_te, fam_tr=ref.fam_tr, fam_te=ref.fam_te,
            cols=cols, ids_tr=ref.ids_tr, ids_te=ref.ids_te,
        )


def view_of_column(col: str) -> str:
    """Sub-view name encoded in a combined4 column label ('header:Machine' -> 'header')."""
    return col.split(COMBINED_SEP, 1)[0] if COMBINED_SEP in col else ""


def combined_blocks(cols: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean mask per sub-view for a combined4 column list, in COMBINED_PARTS order."""
    labels = np.array([view_of_column(str(c)) for c in cols])
    return {part: labels == part for part in COMBINED_PARTS}


def load_view(name: str, use_cache: bool = True) -> ViewData:
    """Convenience function: ``ViewLoader().load(name)``. See :class:`ViewLoader`."""
    return ViewLoader().load(name, use_cache=use_cache)


def load_views(names: Sequence[str], use_cache: bool = True) -> dict[str, ViewData]:
    """Load several views by name into a dict keyed by view name."""
    loader = ViewLoader()
    return {name: loader.load(name, use_cache=use_cache) for name in names}
