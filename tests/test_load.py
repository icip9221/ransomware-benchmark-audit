"""Sanity checks for ViewLoader: shapes, split sizes, ID/family consistency."""
from __future__ import annotations

import numpy as np

from effdim.load import (
    EXPECTED_N_TEST_GW,
    EXPECTED_N_TEST_RW,
    EXPECTED_N_TRAIN_GW,
    EXPECTED_N_TRAIN_RW,
    ViewCache,
    ViewLoader,
)


def _check_split_shape(view) -> None:
    n_tr = EXPECTED_N_TRAIN_GW + EXPECTED_N_TRAIN_RW
    n_te = EXPECTED_N_TEST_GW + EXPECTED_N_TEST_RW
    assert view.X_tr.shape[0] == n_tr
    assert view.X_te.shape[0] == n_te
    assert view.X_tr.shape[1] == view.X_te.shape[1] == len(view.cols)
    assert view.y_tr.sum() == EXPECTED_N_TRAIN_RW
    assert view.y_te.sum() == EXPECTED_N_TEST_RW
    assert (view.y_tr == 0).sum() == EXPECTED_N_TRAIN_GW
    assert (view.y_te == 0).sum() == EXPECTED_N_TEST_GW
    assert set(np.unique(view.fam_tr[view.y_tr == 1]).tolist()) <= set(range(1, 26))
    assert set(np.unique(view.fam_te[view.y_te == 1]).tolist()) <= set(range(26, 41))
    assert set(np.unique(view.fam_tr[view.y_tr == 0]).tolist()) == {0}
    assert set(np.unique(view.fam_te[view.y_te == 0]).tolist()) == {0}


def test_load_header():
    view = ViewLoader().load("header")
    _check_split_shape(view)
    assert view.X_tr.shape[1] == 84


def test_load_imported_dll():
    view = ViewLoader().load("imported_dll")
    _check_split_shape(view)
    assert view.X_tr.shape[1] == 580


def test_load_function_call():
    view = ViewLoader().load("function_call")
    _check_split_shape(view)
    assert view.X_tr.shape[1] == 10272


def test_load_entropy():
    view = ViewLoader().load("entropy")
    _check_split_shape(view)
    assert view.X_tr.shape[1] == 150


def test_load_combined4():
    """The virtual stacked view must line up row-for-row with its parts."""
    from scipy import sparse

    from effdim.load import COMBINED_PARTS, combined_blocks

    loader = ViewLoader()
    combined = loader.load("combined4")
    _check_split_shape(combined)

    parts = [loader.load(p) for p in COMBINED_PARTS]
    assert combined.X_tr.shape[1] == sum(p.X_tr.shape[1] for p in parts)
    assert sparse.issparse(combined.X_tr) and sparse.issparse(combined.X_te)

    blocks = combined_blocks(combined.cols)
    for part in parts:
        mask = blocks[part.name]
        assert mask.sum() == part.X_tr.shape[1]
        # the block must carry that part's values, not just its width
        block = combined.X_tr[:, mask]
        expected = sparse.csr_matrix(part.X_tr)
        assert (block != expected).nnz == 0

    # identity must be shared, otherwise the stack is misaligned
    assert np.array_equal(combined.ids_tr, parts[0].ids_tr)
    assert np.array_equal(combined.y_te, parts[0].y_te)


def test_cache_roundtrip(tmp_path):
    view = ViewLoader().load("entropy", use_cache=False)
    cache = ViewCache(cache_dir=tmp_path)
    cache.save(view)
    reloaded = cache.load("entropy")
    assert reloaded is not None
    assert np.array_equal(view.X_tr, reloaded.X_tr)
    assert np.array_equal(view.y_tr, reloaded.y_tr)
    assert np.array_equal(view.cols, reloaded.cols)


def test_check_int8_safe_rejects_large_counts():
    """Phase 16 R8: the int8 sparse cast must refuse n-gram-sized counts instead of wrapping them."""
    import numpy as np
    import pytest
    from effdim.load import check_int8_safe

    ok = check_int8_safe(np.array([[0.0, 1.0], [1.0, 0.0]]), "imported_dll")
    assert ok.dtype == np.int8 and ok.tolist() == [[0, 1], [1, 0]]
    with pytest.raises(ValueError, match="int8"):
        check_int8_safe(np.array([[0.0, 4251017.0]]), "3gram")
    with pytest.raises(ValueError, match="non-integer"):
        check_int8_safe(np.array([[0.5, 1.0]]), "x")
