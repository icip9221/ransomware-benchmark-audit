"""Unit tests for MFSSelector: family-support + goodware-DF logic."""
from __future__ import annotations

import numpy as np
import pytest

from effdim.filters import MFSSelector
from effdim.load import ViewLoader
from effdim.lofo import LofoSplitter


def test_mfs_keeps_columns_with_enough_family_support_or_goodware_df():
    # 3 RW families x 4 samples, 1 GW block of 4 samples; 3 columns.
    # col0: nonzero in every family -> FS=3
    # col1: nonzero only in family 1 -> FS=1
    # col2: nonzero nowhere in RW, but in all goodware -> FS=0, DF_GW=1.0
    X = np.array(
        [
            [1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0],  # family 1
            [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],  # family 2
            [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],  # family 3
            [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1],  # goodware
        ]
    )
    y = np.array([1] * 12 + [0] * 4)
    family = np.array([1] * 4 + [2] * 4 + [3] * 4 + [0] * 4)

    sel = MFSSelector(m=2, tau=0.0, delta=0.5)
    sel.fit(X, y, family=family)

    assert sel.mask_.tolist() == [True, False, True]


def test_mfs_requires_family():
    with pytest.raises(ValueError):
        MFSSelector().fit(np.zeros((4, 2)), np.array([0, 0, 1, 1]))


def test_mfs_tau_threshold_excludes_sparse_within_family_presence():
    # A column present in only 1/10 samples of its one family -> rate=0.1.
    # No goodware rows at all, so DF_GW=0 for this column; delta=0.5 keeps
    # that OR-clause inert here so the test isolates FS/tau behavior. (A
    # delta of exactly 0.0 would make "DF_GW >= delta" trivially true for
    # every column with zero goodware support, defeating the filter.)
    X = np.zeros((10, 1))
    X[0, 0] = 1
    y = np.ones(10)
    family = np.full(10, 5)

    sel_loose = MFSSelector(m=1, tau=0.0, delta=0.5)  # tau=0 -> "any nonzero" suffices
    sel_loose.fit(X, y, family=family)
    assert sel_loose.mask_[0]

    sel_strict = MFSSelector(m=1, tau=0.5, delta=0.5)  # rate 0.1 < tau=0.5
    sel_strict.fit(X, y, family=family)
    assert not sel_strict.mask_[0]


def test_mfs_on_real_lofo_fold_sparse_view():
    view = ViewLoader().load("imported_dll")
    _held_family, _gw_fold, train_idx, _test_idx = next(
        iter(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
    )
    X_fold = view.X_tr[train_idx]
    y_fold = view.y_tr[train_idx]
    fam_fold = view.fam_tr[train_idx]

    sel = MFSSelector(m=3, tau=0.1, delta=0.05)
    sel.fit(X_fold, y_fold, family=fam_fold)
    assert 0 < sel.mask_.sum() < X_fold.shape[1]
