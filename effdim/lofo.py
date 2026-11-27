"""LOFO (leave-one-family-out) splitting and the LOFO_dead diagnostic.

M1 protocol (the study protocol Sec 4.2): 25 held-out ransomware
families x 5 goodware folds = 125 rounds. ``lofo_dead`` estimates, from
train data alone, how often a column would look dead on an unseen family
— it never touches X_test.
"""
from __future__ import annotations

import logging
from typing import Iterator

import numpy as np
from scipy import sparse
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)


def _col_is_constant(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    if sparse.issparse(X):
        Xc = X.tocsc()
        col_min = np.asarray(Xc.min(axis=0).todense()).ravel()
        col_max = np.asarray(Xc.max(axis=0).todense()).ravel()
    else:
        Xd = np.asarray(X)
        col_min = Xd.min(axis=0)
        col_max = Xd.max(axis=0)
    return col_min == col_max


class LofoSplitter:
    """Generates the 25 x n_gw_folds leave-one-family-out rounds.

    Design decision: the spec calls the goodware split "StratifiedKFold",
    but goodware is a single class (RG=0, family=0) with nothing else to
    stratify on given this module's inputs, so a stratified split reduces
    to a plain shuffled KFold — used directly here.
    """

    def __init__(self, n_gw_folds: int = 5, seed: int = 0) -> None:
        self.n_gw_folds = n_gw_folds
        self.seed = seed

    def split(
        self, y_tr: np.ndarray, fam_tr: np.ndarray
    ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        """Yield (held_family, gw_fold, train_idx, test_idx) for every round.

        train_idx = goodware not in this gw_fold + ransomware not in held_family.
        test_idx = goodware in this gw_fold + ransomware in held_family.
        """
        y_tr = np.asarray(y_tr)
        fam_tr = np.asarray(fam_tr)

        gw_idx = np.where(y_tr == 0)[0]
        kf = KFold(n_splits=self.n_gw_folds, shuffle=True, random_state=self.seed)
        gw_folds = list(kf.split(gw_idx))

        families = sorted(np.unique(fam_tr[y_tr == 1]).tolist())
        for held_family in families:
            rw_test_idx = np.where((y_tr == 1) & (fam_tr == held_family))[0]
            rw_train_idx = np.where((y_tr == 1) & (fam_tr != held_family))[0]
            for gw_fold, (gw_train_pos, gw_test_pos) in enumerate(gw_folds):
                gw_train_idx = gw_idx[gw_train_pos]
                gw_test_idx = gw_idx[gw_test_pos]
                train_idx = np.concatenate([gw_train_idx, rw_train_idx])
                test_idx = np.concatenate([gw_test_idx, rw_test_idx])
                yield held_family, gw_fold, train_idx, test_idx


def lofo_dead(
    X_tr: np.ndarray | sparse.spmatrix,
    y_tr: np.ndarray,
    fam_tr: np.ndarray,
    n_gw_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Per-column fraction of LOFO rounds where the column is constant on the held-out set.

    Design decision: the study protocol Sec 3.2 describes this as a
    fraction "over 25 rounds" (one per held-out family). Here it is
    averaged over all 25 x n_gw_folds rounds (reusing the same
    :class:`LofoSplitter` as the M1 model-evaluation protocol) for a
    lower-variance estimate; this only changes the averaging denominator,
    not the definition of "constant on the held-out set".
    """
    n_cols = X_tr.shape[1]
    dead_counts = np.zeros(n_cols)
    n_rounds = 0
    for _held_family, _gw_fold, _train_idx, test_idx in LofoSplitter(n_gw_folds, seed).split(y_tr, fam_tr):
        dead_counts += _col_is_constant(X_tr[test_idx])
        n_rounds += 1
    return dead_counts / n_rounds
