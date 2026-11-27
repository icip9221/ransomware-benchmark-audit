"""E8 — Sensitivity to empty-vector samples (M1/LOFO, RQ3 follow-up).

Repeats the M1 LOFO grid for the "best" (view, model) config under the
MFS filter — same selection rule as rq1_per_family_recall.py, but read from E3's
M1 results (results/e3/*), not M3 — after removing the ~100 train
samples whose imported_dll AND function_call vectors are BOTH entirely
zero (the exploratory data analysis: static-extraction failures on
packed/obfuscated binaries, not "no behavior"). This is a train-only
exclusion; nothing about the M1 protocol or test data changes otherwise.

The same cross-view ID exclusion set is applied even if the "best" view
isn't imported_dll/function_call itself — these IDs represent samples
where static extraction failed system-wide (see the exploratory data analysis
Sec 5 on family 31), so excluding them consistently across views keeps
the comparison apples-to-apples with the main E3 result for the same
(view, model, filter).

Outputs: results/e8_sensitivity.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from effdim.experiment import ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import LofoSplitter
from experiments.pipeline_lofo_m1 import _prepare_fold, _fit_and_score

logger = logging.getLogger(__name__)


def _empty_vector_ids() -> set[int]:
    """IDs (train+test) with an all-zero vector in BOTH imported_dll and function_call."""
    dll = ViewLoader().load("imported_dll")
    fc = ViewLoader().load("function_call")

    def empty_mask(X) -> np.ndarray:
        return np.asarray((X != 0).sum(axis=1)).ravel() == 0

    dll_ids = np.concatenate([dll.ids_tr, dll.ids_te])
    dll_empty = np.concatenate([empty_mask(dll.X_tr), empty_mask(dll.X_te)])
    fc_ids = np.concatenate([fc.ids_tr, fc.ids_te])
    fc_empty = np.concatenate([empty_mask(fc.X_tr), empty_mask(fc.X_te)])

    dll_map = dict(zip(dll_ids.tolist(), dll_empty.tolist()))
    fc_map = dict(zip(fc_ids.tolist(), fc_empty.tolist()))
    common_ids = set(dll_map) & set(fc_map)
    return {i for i in common_ids if dll_map[i] and fc_map[i]}


def _drop_train_ids(view: ViewData, drop_ids: set[int]) -> ViewData:
    keep = np.array([i not in drop_ids for i in view.ids_tr])
    n_dropped = int((~keep).sum())
    logger.info("view=%s: dropping %d/%d train samples (empty-vector IDs)", view.name, n_dropped, len(keep))
    X_tr = view.X_tr[keep] if not sparse.issparse(view.X_tr) else view.X_tr.tocsr()[keep]
    return ViewData(
        name=view.name, X_tr=X_tr, X_te=view.X_te,
        y_tr=view.y_tr[keep], y_te=view.y_te,
        fam_tr=view.fam_tr[keep], fam_te=view.fam_te,
        cols=view.cols, ids_tr=view.ids_tr[keep], ids_te=view.ids_te,
    )


def _pick_best_config(e3_dir: Path) -> tuple[str, str]:
    frames = []
    for path in sorted(e3_dir.glob("*_mfs_*.csv")):
        # skip m-sweep files (mfs_m1, mfs_m2, ...); keep only the plain locked "mfs" tag
        name_parts = path.stem.split("_")
        if "mfs" in name_parts:
            idx = name_parts.index("mfs")
            if idx + 1 < len(name_parts) and name_parts[idx + 1].isdigit():
                continue  # this is e.g. ..._mfs_m3_... style leftover, not expected here but safe
        df = pd.read_csv(path)
        if (df["filter"] == "mfs").any():
            frames.append(df[df["filter"] == "mfs"])
    if not frames:
        raise FileNotFoundError(f"No locked-'mfs' E3 result files found in {e3_dir}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["mcc"].notna()]
    by = df.groupby(["view", "model"])["mcc"].median().sort_values(ascending=False)
    best_view, best_model = by.index[0]
    logger.info("Best (view, model) under locked MFS on M1: %s / %s (median MCC=%.4f)", best_view, best_model, by.iloc[0])
    return best_view, best_model


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--locked", type=Path, default=Path("configs/locked.yaml"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--val-size", type=float, default=0.15)
    args = parser.parse_args(argv)

    with open(args.locked) as f:
        locked = yaml.safe_load(f)

    best_view, best_model = _pick_best_config(args.e3_dir)
    params = locked[best_view]
    mfs_params = {"m": params["m"], "tau": params["tau"], "delta": params["delta"]}
    k = params["k"]

    drop_ids = _empty_vector_ids()
    logger.info("Total empty-vector sample IDs (train+test, both dll+function_call empty): %d", len(drop_ids))

    view = ViewLoader().load(best_view)
    view_reduced = _drop_train_ids(view, drop_ids)

    from joblib import Parallel, delayed

    seeds = list(range(args.seeds)) if best_model in {"rf", "lightgbm"} else [0]
    models_and_seeds = [(best_model, s) for s in seeds]

    def run_fold(view_data, held_family, gw_fold, train_idx, test_idx):
        base = {"held_family": held_family, "gw_fold": gw_fold}
        rows = []
        try:
            X_fit, y_fit, X_val, y_val, X_test, y_test, n_kept = _prepare_fold(
                view_data, best_view, "mfs", train_idx, test_idx, k, mfs_params, args.val_size
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fold prep failed: %s", exc)
            return [{**base, "model": m, "seed": s, "mcc": float("nan")} for m, s in models_and_seeds]
        for model_name, seed in models_and_seeds:
            try:
                metrics = _fit_and_score(X_fit, y_fit, X_val, y_val, X_test, y_test, model_name, seed)
                rows.append({**base, "model": model_name, "seed": seed, "mcc": metrics["mcc"]})
            except Exception as exc:  # noqa: BLE001
                logger.warning("Round failed: %s", exc)
                rows.append({**base, "model": model_name, "seed": seed, "mcc": float("nan")})
        return rows

    rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view_reduced.y_tr, view_reduced.fam_tr))
    fold_results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_fold)(view_reduced, hf, gf, tr, te) for (hf, gf, tr, te) in rounds
    )
    after_rows = [r for fr in fold_results for r in fr]
    after_df = pd.DataFrame(after_rows)
    median_after = float(after_df["mcc"].median())

    before_frames = [pd.read_csv(p) for p in sorted(args.e3_dir.glob(f"{best_view}_mfs_{best_model}.csv"))]
    if not before_frames:
        raise FileNotFoundError(f"No before-comparison file {best_view}_mfs_{best_model}.csv in {args.e3_dir}")
    before_df = pd.concat(before_frames, ignore_index=True)
    before_df = before_df[before_df["mcc"].notna()]
    median_before = float(before_df["mcc"].median())

    result = pd.DataFrame(
        [
            {
                "view": best_view,
                "model": best_model,
                "filter": "mfs",
                "n_removed_train": int(len(view.ids_tr) - len(view_reduced.ids_tr)),
                "median_mcc_before": median_before,
                "median_mcc_after": median_after,
                "delta_mcc": median_after - median_before,
                "n_rounds_before": int(len(before_df)),
                "n_rounds_after": int(after_df["mcc"].notna().sum()),
            }
        ]
    )
    print(result.to_string(index=False))
    ResultsWriter.write_summary(result, Path("results/e8_sensitivity.csv"))


if __name__ == "__main__":
    main()
