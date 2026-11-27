"""Train-only column statistics used to predict dead-on-test columns (RQ2).

Every function/method here takes only train-split data — there is no
test-data parameter anywhere in this module, so it structurally cannot
leak into test.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import sparse
from sklearn.feature_selection import chi2, mutual_info_classif

logger = logging.getLogger(__name__)


def document_frequency(X: np.ndarray | sparse.spmatrix, mask: np.ndarray | None = None) -> np.ndarray:
    """Fraction of rows (optionally restricted by a boolean ``mask``) with x_ij != 0, per column."""
    if mask is not None:
        X = X[mask]
    n = X.shape[0]
    if n == 0:
        return np.zeros(X.shape[1])
    nnz = np.asarray((X != 0).sum(axis=0)).ravel()
    return nnz / n


def chi2_scores(X: np.ndarray | sparse.spmatrix, y: np.ndarray) -> np.ndarray:
    """Chi-square statistic of each column against binary label ``y`` (requires X >= 0)."""
    scores, _ = chi2(X, y)
    return np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)


def mi_scores(X: np.ndarray | sparse.spmatrix, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Mutual information of each column with binary label ``y``.

    ``discrete_features='auto'``: sparse input (DLL/API presence views) is
    treated as discrete, dense input (header/entropy) as continuous —
    sklearn's own 'auto' rule, not a guess made here.
    """
    return np.asarray(mutual_info_classif(X, y, discrete_features="auto", random_state=seed))


class TrainColumnStatistics:
    """DF / family-support / chi2 / MI statistics, computed on train data only.

    ``family`` holds the train-only family id per row (0 = goodware,
    1..25 = ransomware families).
    """

    def __init__(self, X: np.ndarray | sparse.spmatrix, y: np.ndarray, family: np.ndarray) -> None:
        self.X = X
        self.y = np.asarray(y)
        self.family = np.asarray(family)
        self._rw_families = np.unique(self.family[self.y == 1])

    def df(self) -> np.ndarray:
        return document_frequency(self.X)

    def df_rw(self) -> np.ndarray:
        return document_frequency(self.X, self.y == 1)

    def df_gw(self) -> np.ndarray:
        return document_frequency(self.X, self.y == 0)

    def family_support(self, tau: float = 0.0) -> np.ndarray:
        """FS_tau: number of RW train families with per-family presence rate >= tau.

        ``tau=0`` means "present in >=1 sample of the family" (rate > 0):
        the plain family-support FS_j of the study protocol Sec 3.2. This
        is deliberately a strict ``> 0`` special case, not ``>= 0`` (which
        would always be true and count every family).
        """
        fs = np.zeros(self.X.shape[1])
        for f in self._rw_families:
            mask = (self.y == 1) & (self.family == f)
            rate = document_frequency(self.X, mask)
            fs += (rate > tau) if tau <= 0 else (rate >= tau)
        return fs

    def chi2_scores(self) -> np.ndarray:
        """Chi-square statistic of each column against the RG label (requires X >= 0)."""
        return chi2_scores(self.X, self.y)

    def mi_scores(self, seed: int = 0) -> np.ndarray:
        """Mutual information of each column with the RG label."""
        return mi_scores(self.X, self.y, seed=seed)
