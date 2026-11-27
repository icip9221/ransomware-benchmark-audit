"""Effective-dimensionality diagnostics (RQ4): k95, participation ratio, n_varying.

PCA runs on non-constant columns only — constant columns cannot carry
variance and would just pad the spectrum with zero eigenvalues. A full
economy SVD (``svd_solver='full'``) is used so the complete eigenvalue
spectrum is available, which the participation ratio needs exactly (not an
approximation from a truncated top-k).
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def _nonconstant_mask(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    if sparse.issparse(X):
        Xc = X.tocsc()
        col_min = np.asarray(Xc.min(axis=0).todense()).ravel()
        col_max = np.asarray(Xc.max(axis=0).todense()).ravel()
    else:
        Xd = np.asarray(X)
        col_min = Xd.min(axis=0)
        col_max = Xd.max(axis=0)
    return col_min != col_max


class EffectiveDimensionality:
    """PCA-based effective-dimensionality summary for one data matrix.

    Columns are standardized (zero mean, unit variance) before PCA, i.e.
    PCA runs on the correlation matrix rather than the raw covariance
    matrix. Design decision: views mix wildly different units and scales
    (e.g. header.csv has byte-offset fields in the millions next to
    near-boolean flags); without standardizing, PCA on the raw covariance
    is dominated by whichever column happens to have the largest absolute
    variance, collapsing k95 to 1 regardless of how many columns actually
    carry independent information (observed on header.csv). Binary
    presence views (DLL/API) are standardized the same way for
    consistency across views, after already being densified to their
    non-constant columns only.
    """

    def __init__(self, variance_threshold: float = 0.95) -> None:
        self.variance_threshold = variance_threshold

    def _fit_pca(self, X: np.ndarray | sparse.spmatrix) -> tuple[PCA | None, int]:
        mask = _nonconstant_mask(X)
        n_varying = int(mask.sum())
        if n_varying == 0:
            return None, 0
        X_varying = X[:, mask]
        if sparse.issparse(X_varying):
            X_varying = np.asarray(X_varying.todense())
        X_varying = StandardScaler().fit_transform(X_varying.astype(np.float64))
        n_samples = X_varying.shape[0]
        n_components = min(n_samples - 1, n_varying)
        if n_components < 1:
            return None, n_varying
        pca = PCA(n_components=n_components, svd_solver="full")
        pca.fit(X_varying)
        return pca, n_varying

    def summary(self, X: np.ndarray | sparse.spmatrix) -> dict:
        """Return n_samples, n_cols, n_varying, k95, participation_ratio for X."""
        n_samples, n_cols = X.shape
        pca, n_varying = self._fit_pca(X)
        if pca is None:
            return {
                "n_samples": n_samples,
                "n_cols": n_cols,
                "n_varying": n_varying,
                "k95": 0,
                "participation_ratio": 0.0,
            }
        ratios = pca.explained_variance_ratio_
        cumsum = np.cumsum(ratios)
        k95 = int(np.argmax(cumsum >= self.variance_threshold) + 1)
        pr = 1.0 / np.sum(ratios**2) if ratios.sum() > 0 else 0.0
        return {
            "n_samples": n_samples,
            "n_cols": n_cols,
            "n_varying": n_varying,
            "k95": k95,
            "participation_ratio": float(pr),
        }

    def k95(self, X: np.ndarray | sparse.spmatrix) -> int:
        return self.summary(X)["k95"]

    def participation_ratio(self, X: np.ndarray | sparse.spmatrix) -> float:
        return self.summary(X)["participation_ratio"]

    @staticmethod
    def n_varying(X: np.ndarray | sparse.spmatrix) -> int:
        return int(_nonconstant_mask(X).sum())
