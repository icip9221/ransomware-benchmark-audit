"""Cross-checks against the independent audit numbers (the exploratory data analysis).

If any of these fail, there is a bug in load.py/taxonomy.py — find and fix
it before trusting any other result in this repo.
"""
from __future__ import annotations

import numpy as np

from effdim.load import ViewLoader
from effdim.taxonomy import ColumnClass, ColumnTaxonomy

EXPECTED = {
    "imported_dll": {"n_cols": 580, "n_B": 533, "n_C": 4},
    "function_call": {"n_cols": 10272, "n_B": 7982, "n_C": 311},
    # The prompt/audit's "104" is columns constant on test REGARDLESS of
    # train (i.e. class B union class D); entropy is the only one of the 3
    # spec-checked views with D > 0 (3 globally-constant columns: .textbss,
    # bb0, bss), so strict class B (var>0 on train, var=0 on test, per
    # the study protocol Sec 3.1) is 104 - 3 = 101. Verified by
    # reproducing the source notebook's `(Xte.nunique() == 1).sum()` (a
    # simpler test-only-constant count) directly against entropy.csv: it
    # returns 104, matching B(101) + D(3) exactly. header.csv cross-checks
    # the same way: D=7 here matches the audit's "7 globally constant columns".
    "entropy": {"n_cols": 150, "n_B": 101, "n_D": 3, "n_B_plus_D_matches_audit": 104},
}
EXPECTED_OOV_DLL_NAMES = {"glu32.dll", "opengl32.dll", "ucrtbased.dll", "vcruntime140d.dll"}


def _classify(name: str):
    view = ViewLoader().load(name)
    classes = ColumnTaxonomy().classify(view.X_tr, view.X_te)
    return view, classes


def test_imported_dll_taxonomy_counts():
    view, classes = _classify("imported_dll")
    exp = EXPECTED["imported_dll"]
    assert view.X_tr.shape[1] == exp["n_cols"]
    assert int((classes == ColumnClass.B_DEAD_TEST.value).sum()) == exp["n_B"]
    c_mask = classes == ColumnClass.C_OOV.value
    assert int(c_mask.sum()) == exp["n_C"]
    assert set(view.cols[c_mask].tolist()) == EXPECTED_OOV_DLL_NAMES


def test_function_call_taxonomy_counts():
    view, classes = _classify("function_call")
    exp = EXPECTED["function_call"]
    assert view.X_tr.shape[1] == exp["n_cols"]
    assert int((classes == ColumnClass.B_DEAD_TEST.value).sum()) == exp["n_B"]
    assert int((classes == ColumnClass.C_OOV.value).sum()) == exp["n_C"]


def test_entropy_taxonomy_counts():
    view, classes = _classify("entropy")
    exp = EXPECTED["entropy"]
    assert view.X_tr.shape[1] == exp["n_cols"]
    n_b = int((classes == ColumnClass.B_DEAD_TEST.value).sum())
    n_d = int((classes == ColumnClass.D_DEAD_BOTH.value).sum())
    assert n_b == exp["n_B"]
    assert n_d == exp["n_D"]
    assert n_b + n_d == exp["n_B_plus_D_matches_audit"]


def test_header_taxonomy_runs_and_reports():
    # No fixed expected numbers for header in the spec (Sec 6 says "báo cáo") —
    # just confirm it runs; the breakdown is printed for manual comparison.
    view, classes = _classify("header")
    assert view.X_tr.shape[1] > 0
    counts = {cls.value: int((classes == cls.value).sum()) for cls in ColumnClass}
    print("header taxonomy:", counts)


def test_empty_vector_samples_and_family_31():
    dll = ViewLoader().load("imported_dll")
    fc = ViewLoader().load("function_call")

    def empty_row_mask(X) -> np.ndarray:
        return np.asarray((X != 0).sum(axis=1)).ravel() == 0

    dll_ids = np.concatenate([dll.ids_tr, dll.ids_te])
    dll_fam = np.concatenate([dll.fam_tr, dll.fam_te])
    dll_empty = np.concatenate([empty_row_mask(dll.X_tr), empty_row_mask(dll.X_te)])

    fc_ids = np.concatenate([fc.ids_tr, fc.ids_te])
    fc_empty = np.concatenate([empty_row_mask(fc.X_tr), empty_row_mask(fc.X_te)])

    order_dll = np.argsort(dll_ids)
    dll_ids, dll_fam, dll_empty = dll_ids[order_dll], dll_fam[order_dll], dll_empty[order_dll]
    order_fc = np.argsort(fc_ids)
    fc_ids_sorted, fc_empty_sorted = fc_ids[order_fc], fc_empty[order_fc]

    assert np.array_equal(dll_ids, fc_ids_sorted), "ID ordering mismatch between views"

    both_empty = dll_empty & fc_empty_sorted
    assert int(both_empty.sum()) == 100

    fam31_mask = dll_fam == 31
    assert int(fam31_mask.sum()) == 34
    assert int(both_empty[fam31_mask].sum()) == 34


def test_majority_baseline():
    view = ViewLoader().load("header")
    assert int(view.y_te.sum()) == 385
    assert len(view.y_te) == 518
