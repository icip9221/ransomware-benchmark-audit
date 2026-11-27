"""Sanity checks for LofoSplitter: round count, no train/test overlap, coverage."""
from __future__ import annotations

import numpy as np

from effdim.load import ViewLoader
from effdim.lofo import LofoSplitter, lofo_dead


def test_lofo_splitter_round_count_and_no_overlap():
    view = ViewLoader().load("header")
    rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
    assert len(rounds) == 125

    seen_families = set()
    for held_family, gw_fold, train_idx, test_idx in rounds:
        assert 1 <= held_family <= 25
        assert 0 <= gw_fold < 5
        seen_families.add(held_family)

        assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
        assert len(train_idx) + len(test_idx) == len(view.y_tr)

        # test_idx = held-out family (all RW) + a goodware fold; train_idx must
        # contain no sample of the held-out family and no test-fold goodware.
        assert not np.any(view.fam_tr[train_idx] == held_family)

    assert seen_families == set(range(1, 26))


def test_lofo_dead_shape_and_range():
    view = ViewLoader().load("entropy")
    dead = lofo_dead(view.X_tr, view.y_tr, view.fam_tr, n_gw_folds=2, seed=0)
    assert dead.shape == (view.X_tr.shape[1],)
    assert np.all((dead >= 0) & (dead <= 1))
