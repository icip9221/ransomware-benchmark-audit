"""Feature selectors (RQ3): MFS (proposed) plus baselines, all sklearn Transformers.

Every selector's ``fit()`` sees train-fold data only. ``MFSSelector``
additionally needs the fold's ``family`` labels, passed as a Pipeline
fit_param (``selector__family=...``); the baselines need nothing extra.
``OracleASelector`` is the one deliberate exception — diagnostic/oracle
only, requires an explicit reference held-out set as a fit_param
(``selector__oracle_X_ref=...``); see its docstring for what may be passed
there under M1 vs M3.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

from effdim.train_stats import TrainColumnStatistics, chi2_scores, document_frequency, mi_scores

logger = logging.getLogger(__name__)


def _col_variance_nonzero(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    if sparse.issparse(X):
        Xc = X.tocsc()
        col_min = np.asarray(Xc.min(axis=0).todense()).ravel()
        col_max = np.asarray(Xc.max(axis=0).todense()).ravel()
    else:
        Xd = np.asarray(X)
        col_min = Xd.min(axis=0)
        col_max = Xd.max(axis=0)
    return col_min != col_max


def _topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    k = max(0, min(k, len(scores)))
    mask = np.zeros(len(scores), dtype=bool)
    if k == 0:
        return mask
    top_idx = np.argpartition(scores, -k)[-k:]
    mask[top_idx] = True
    return mask


class _MaskSelector(BaseEstimator, TransformerMixin):
    """Shared transform(): keep columns where ``self.mask_`` is True."""

    def transform(self, X):
        mask = self.mask_
        if mask.sum() == 0:
            logger.warning(
                "%s selected 0 columns — downstream estimator will see an empty feature matrix",
                type(self).__name__,
            )
        return X[:, mask]


DELTA_MODES = ("absolute", "per_family", "off")


class MFSSelector(_MaskSelector):
    """Min-family-support filter — the paper's proposed selector.

    Keeps column j if ``FS_tau_j >= m`` (present at rate >= tau in at
    least m RW train families) OR the goodware clause fires. The goodware
    clause exists so goodware-specific columns, which have no "family"
    concept, are not discarded; ``delta_mode`` controls it (audit B5 /
    bug #7 — with ``absolute`` and delta=0.05 the clause fires for every
    column present in ~57 goodware files, which on the sparse views is 61%
    (DLL) and 87% (API) of everything MFS keeps, so MFS degenerates into a
    goodware document-frequency filter):

    - ``"absolute"`` (default, the proposal's formula and the locked
      configuration): keep if ``DF_GW_j >= delta``.
    - ``"per_family"``: keep if ``DF_GW_j >= delta`` **and** the column is
      present (rate >= tau) in at least one RW train family — i.e. the
      goodware clause can only rescue columns that also carry some family
      signal, not columns seen exclusively in goodware.
    - ``"off"``: pure family support, no goodware clause.
    """

    def __init__(self, m: int = 3, tau: float = 0.1, delta: float = 0.05, delta_mode: str = "absolute") -> None:
        self.m = m
        self.tau = tau
        self.delta = delta
        self.delta_mode = delta_mode

    def fit(self, X, y=None, family=None):
        if family is None:
            raise ValueError(
                "MFSSelector.fit requires `family` — pass via Pipeline fit_param selector__family=..."
            )
        if self.delta_mode not in DELTA_MODES:
            raise ValueError(f"delta_mode must be one of {DELTA_MODES}, got {self.delta_mode!r}")
        stats = TrainColumnStatistics(X, y, family)
        self.family_support_ = stats.family_support(tau=self.tau)
        self.df_gw_ = stats.df_gw()
        fs_clause = self.family_support_ >= self.m
        if self.delta_mode == "absolute":
            gw_clause = self.df_gw_ >= self.delta
        elif self.delta_mode == "per_family":
            gw_clause = (self.df_gw_ >= self.delta) & (self.family_support_ >= 1)
        else:
            gw_clause = np.zeros_like(fs_clause, dtype=bool)
        self.fs_clause_ = fs_clause
        self.gw_clause_ = gw_clause
        self.mask_ = fs_clause | gw_clause
        return self


class DFTopK(_MaskSelector):
    """Keeps the k columns with the highest train document frequency."""

    def __init__(self, k: int = 100) -> None:
        self.k = k

    def fit(self, X, y=None):
        self.scores_ = document_frequency(X)
        self.mask_ = _topk_mask(self.scores_, self.k)
        return self


class VarianceTopK(_MaskSelector):
    """Keeps the k columns with the highest train variance.

    A top-k rendering of the "VarThr" baseline in the study protocol Sec
    3.3, so it can be compared at the same column budget as the other
    top-k filters instead of tuning a variance threshold to hit ~k columns.
    """

    def __init__(self, k: int = 100) -> None:
        self.k = k

    def fit(self, X, y=None):
        if sparse.issparse(X):
            mean = np.asarray(X.mean(axis=0)).ravel()
            mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
            self.scores_ = mean_sq - mean**2
        else:
            self.scores_ = np.asarray(X).var(axis=0)
        self.mask_ = _topk_mask(self.scores_, self.k)
        return self


class Chi2TopK(_MaskSelector):
    """Keeps the k columns with the highest chi2 statistic against the RG label."""

    def __init__(self, k: int = 100) -> None:
        self.k = k

    def fit(self, X, y=None):
        self.scores_ = chi2_scores(X, y)
        self.mask_ = _topk_mask(self.scores_, self.k)
        return self


class MITopK(_MaskSelector):
    """Keeps the k columns with the highest mutual information against the RG label."""

    def __init__(self, k: int = 100, seed: int = 0) -> None:
        self.k = k
        self.seed = seed

    def fit(self, X, y=None):
        self.scores_ = mi_scores(X, y, seed=self.seed)
        self.mask_ = _topk_mask(self.scores_, self.k)
        return self


class L1LRSelector(_MaskSelector):
    """Keeps columns with nonzero L1-logistic-regression coefficients.

    Searches a small grid of C so the number of nonzero-coefficient
    columns lands as close as possible to ``k`` (the study protocol, Sec
    3.3: "C tuned to yield ~k columns").
    """

    def __init__(
        self,
        k: int = 100,
        seed: int = 0,
        c_grid: tuple[float, ...] | None = None,
        max_iter: int = 2000,
    ) -> None:
        self.k = k
        self.seed = seed
        self.c_grid = c_grid
        self.max_iter = max_iter

    def fit(self, X, y=None):
        c_grid = self.c_grid or tuple(np.logspace(-4, 2, 13))
        best_mask, best_c, best_diff = None, None, np.inf
        for c in c_grid:
            clf = LogisticRegression(
                penalty="l1", solver="liblinear", C=c, max_iter=self.max_iter, random_state=self.seed
            )
            clf.fit(X, y)
            mask = np.abs(clf.coef_).ravel() > 1e-12
            diff = abs(int(mask.sum()) - self.k)
            if diff < best_diff:
                best_diff, best_mask, best_c = diff, mask, c
            if diff == 0:
                break
        if best_mask is None or best_mask.sum() == 0:
            logger.warning("L1LRSelector: no C in grid gave nonzero coefficients — keeping all columns")
            best_mask = np.ones(X.shape[1], dtype=bool)
        self.mask_ = best_mask
        self.chosen_C_ = best_c
        return self


class BlockwiseMFSSelector(_MaskSelector):
    """MFS applied independently to each sub-view block of the combined4 view.

    The locked m differs per view (entropy 1, header 2, imported_dll 2,
    function_call 12) because the views have very different column counts and
    sparsity, so applying one global m to the stacked matrix would silently
    re-tune three of the four. ``block_params`` maps a block mask to that
    block's own (m, tau, delta).

    ``blocks`` maps block name -> boolean column mask; ``block_params`` maps the
    same names -> {"m", "tau", "delta"}. Columns in no block are kept as-is,
    which cannot happen for a well-formed combined4 but would otherwise drop
    data silently.
    """

    def __init__(self, blocks: dict[str, np.ndarray], block_params: dict[str, dict]) -> None:
        self.blocks = blocks
        self.block_params = block_params

    def fit(self, X, y=None, family=None):
        if family is None:
            raise ValueError(
                "BlockwiseMFSSelector.fit requires `family` — pass via Pipeline fit_param "
                "selector__family=..."
            )
        mask = np.ones(X.shape[1], dtype=bool)
        covered = np.zeros(X.shape[1], dtype=bool)
        self.block_kept_ = {}
        for name, block_mask in self.blocks.items():
            if not block_mask.any():
                continue
            covered |= block_mask
            params = self.block_params[name]
            sub = MFSSelector(**params)
            sub.fit(X[:, block_mask], y, family=family)
            idx = np.flatnonzero(block_mask)
            mask[idx] = sub.mask_
            self.block_kept_[name] = int(sub.mask_.sum())
        if not covered.all():
            logger.warning("%d columns belong to no block and were kept unfiltered", int((~covered).sum()))
        self.mask_ = mask
        return self


class BlockMaxAbsScaler(BaseEstimator, TransformerMixin):
    """Scale only the named column blocks to [0, 1] by their train max, sparse-safe.

    the study protocol asks for MinMaxScaler on the dense views (header,
    entropy) and nothing on the binary ones. MinMaxScaler cannot take sparse
    input (it would have to densify to subtract the per-column minimum), and
    combined4 is sparse by necessity. Since every value in this dataset is
    non-negative, dividing by the column max is identical to MinMax for any
    column whose minimum is 0, and differs only in the lower endpoint for the
    24 header columns with a positive minimum — a documented deviation, taken
    so the stacked matrix can stay sparse.
    """

    def __init__(self, blocks_to_scale: np.ndarray) -> None:
        self.blocks_to_scale = blocks_to_scale

    def fit(self, X, y=None):
        cols = sparse.csc_matrix(X) if sparse.issparse(X) else np.asarray(X)
        if sparse.issparse(X):
            maxima = np.asarray(cols.max(axis=0).todense()).ravel()
        else:
            maxima = cols.max(axis=0)
        scale = np.ones(X.shape[1], dtype=float)
        target = self.blocks_to_scale & (maxima > 0)
        scale[target] = maxima[target]
        self.scale_ = scale
        return self

    def transform(self, X):
        inv = sparse.diags(1.0 / self.scale_)
        if sparse.issparse(X):
            return (X @ inv).tocsr()
        return np.asarray(X) / self.scale_


class OracleASelector(_MaskSelector):
    """Keeps class-A columns (live on train AND a reference held-out set) — ORACLE ONLY.

    Requires the reference set as a fit_param (``oracle_X_ref``); never
    reads any global/module-level test data. Under M1 (LOFO), the
    orchestrating experiment must pass that round's own held-out fold
    (itself carved from X_tr — never the real X_test) as the reference, so
    this stays leakage-safe within M1. Under M3, the real X_test is
    passed. Always report results from this selector as "oracle — uses
    held-out data", never as a fair baseline against models that only see
    the train fold.
    """

    def fit(self, X, y=None, oracle_X_ref=None):
        if oracle_X_ref is None:
            raise ValueError(
                "OracleASelector.fit requires oracle_X_ref — pass via Pipeline fit_param "
                "selector__oracle_X_ref=..."
            )
        logger.warning(
            "OracleASelector.fit() reads a held-out reference set — oracle/diagnostic use only, "
            "never a fair baseline."
        )
        tr_varies = _col_variance_nonzero(X)
        ref_varies = _col_variance_nonzero(oracle_X_ref)
        self.mask_ = tr_varies & ref_varies
        return self
