"""Pipeline factory: view-appropriate scaler + selector + classifier (RQ3).

Every classifier's hyperparameters are fixed per the study protocol Sec
4.3 — no tuning, so the same grid is fair across filters.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from effdim.filters import (
    Chi2TopK,
    DFTopK,
    L1LRSelector,
    MFSSelector,
    MITopK,
    OracleASelector,
    VarianceTopK,
)

logger = logging.getLogger(__name__)

# header/entropy are dense with mixed scales -> MinMaxScaler. DLL/API are
# already 0/1 binary presence: scaling would be a no-op for tree/linear
# margins and would force sparse data dense, so they are left unscaled —
# matches the study protocol Sec 4.3.
SCALED_VIEWS = frozenset({"header", "entropy"})

MODEL_NAMES = ("logreg", "linsvc", "knn", "rf", "lightgbm")
# Only rf and lightgbm have run-to-run randomness worth averaging over
# multiple seeds; logreg/linsvc/knn are deterministic given the data — per
# The study protocol, Sec 5: "kNN/SVM/LR need only 1 seed".
SEEDED_MODELS = frozenset({"rf", "lightgbm"})

FILTER_NAMES = ("none", "df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a")
# Filters needing no extra fit_param at all beyond (X, y).
_TOPK_FACTORIES: dict[str, Callable[[int, int], Any]] = {
    "df_topk": lambda k, seed: DFTopK(k=k),
    "var_topk": lambda k, seed: VarianceTopK(k=k),
    "chi2_topk": lambda k, seed: Chi2TopK(k=k),
    "mi_topk": lambda k, seed: MITopK(k=k, seed=seed),
    "l1_lr": lambda k, seed: L1LRSelector(k=k, seed=seed),
}


def make_model(name: str, seed: int = 0):
    """Construct one of the 5 fixed-hyperparameter classifiers."""
    if name == "logreg":
        return LogisticRegression(
            penalty="l2", C=1.0, class_weight="balanced", max_iter=2000, random_state=seed
        )
    if name == "linsvc":
        return LinearSVC(C=1.0, random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute")
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500, max_features="sqrt", random_state=seed, n_jobs=1
        )
    if name == "lightgbm":
        # n_jobs=1 is required, not optional: LightGBM's sklearn API defaults to
        # using every CPU core internally (independent of OMP_NUM_THREADS and
        # unaffected by it in practice), so leaving this unset means every
        # parallel joblib worker also spawns its own multi-core LightGBM thread
        # pool -- severe oversubscription discovered when Phase 4's E3 grid
        # stalled to ~4x its expected runtime with near-100% CPU but little
        # progress.
        return lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=1
        )
    raise ValueError(f"Unknown model '{name}'; expected one of {MODEL_NAMES}")


def make_selector(filter_name: str, k: int, seed: int, mfs_params: dict | None = None):
    """Construct the selector step for one filter, or None for 'none'."""
    if filter_name == "none":
        return None
    if filter_name == "mfs":
        params = mfs_params or {}
        return MFSSelector(**params)
    if filter_name == "oracle_a":
        return OracleASelector()
    factory = _TOPK_FACTORIES.get(filter_name)
    if factory is None:
        raise ValueError(f"Unknown filter '{filter_name}'; expected one of {FILTER_NAMES}")
    return factory(k, seed)


def _preprocessing_steps(view_name: str, selector, legacy_order: bool) -> list:
    """Order the scaler/selector steps.

    Default (Phase 7, audit B4): **selector first, then scaler**. MFS and the
    DF-based filters test presence as ``x != 0``; MinMaxScaler maps each
    column's minimum to 0, so running it first turns the 24 header columns
    with a positive minimum into fake zeros (20 075 cells, 5/84 columns of
    the MFS mask). Selecting on raw values and scaling only the kept columns
    fixes that. All dense values in this dataset are >= 0, so Chi2TopK is
    unaffected by receiving raw input.

    ``legacy_order=True`` reproduces the Phase 3–6 pipeline (scaler → selector),
    which is the order under which ``configs/locked.yaml`` was chosen and the
    primary M3 was run.
    """
    scaler = ("scaler", MinMaxScaler()) if view_name in SCALED_VIEWS else None
    sel = ("selector", selector) if selector is not None else None
    ordered = [scaler, sel] if legacy_order else [sel, scaler]
    return [s for s in ordered if s is not None]


def make_preprocessing_pipeline(
    view_name: str,
    filter_name: str,
    k: int = 100,
    seed: int = 0,
    mfs_params: dict | None = None,
    legacy_order: bool = False,
) -> Pipeline | None:
    """Build the selector+scaler-only part of the pipeline (no classifier), or None if it's a no-op.

    Split out from :func:`make_pipeline` so a caller running several
    models/seeds over the same fold can fit this ONCE and reuse the
    transformed features — selector choice depends only on (view, filter,
    fold) data, never on which classifier or classifier-seed follows.
    Sharing it also fixes a subtle correctness issue: refitting a seeded
    selector (MITopK, L1LRSelector) per classifier-seed would let
    different rf/lightgbm seeds silently select different columns,
    conflating feature-selection variance with classifier variance.

    Step order: see :func:`_preprocessing_steps` (selector → scaler by
    default; ``legacy_order=True`` for the Phase 3–6 scaler → selector).
    """
    selector = make_selector(filter_name, k, seed, mfs_params)
    steps = _preprocessing_steps(view_name, selector, legacy_order)
    return Pipeline(steps) if steps else None


def make_pipeline(
    view_name: str,
    filter_name: str,
    model_name: str,
    k: int = 100,
    seed: int = 0,
    mfs_params: dict | None = None,
    legacy_order: bool = False,
) -> Pipeline:
    """Build a full Pipeline([selector?], [scaler?], classifier) for one (view, filter, model) combo.

    Convenience/simple-usage entry point (used by tests and one-off runs).
    ``experiments/pipeline_lofo_m1.py`` uses :func:`make_preprocessing_pipeline`
    + :func:`make_model` directly instead, to share preprocessing across models.
    """
    selector = make_selector(filter_name, k, seed, mfs_params)
    steps = _preprocessing_steps(view_name, selector, legacy_order)
    steps.append(("clf", make_model(model_name, seed=seed)))
    return Pipeline(steps)


def cast_for_model(X, model_name: str):
    """LightGBM's sklearn API rejects sparse int8 input outright (no auto-cast, unlike sklearn
    estimators) — cast to float64 only when needed, to avoid densifying/copying otherwise."""
    if model_name != "lightgbm":
        return X
    if sparse.issparse(X):
        return X.astype(np.float64)
    return np.asarray(X, dtype=np.float64)
