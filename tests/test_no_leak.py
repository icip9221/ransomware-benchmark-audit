"""Confirms no filter secretly depends on X_test.

Fits each filter on one LOFO train fold, then mutates the view's real
X_test in place with random noise and refits an identical filter on the
SAME train fold. If a filter's mask changes, it must have read something
outside the (X, y[, family]) arguments passed to ``fit`` — a leakage bug.
"""
from __future__ import annotations

import numpy as np
import pytest

from effdim.filters import Chi2TopK, DFTopK, MFSSelector, MITopK, VarianceTopK
from effdim.load import ViewLoader
from effdim.lofo import LofoSplitter


@pytest.mark.parametrize(
    "filter_cls,kwargs",
    [
        (MFSSelector, {"m": 3, "tau": 0.1, "delta": 0.05}),
        (DFTopK, {"k": 50}),
        (VarianceTopK, {"k": 50}),
        (Chi2TopK, {"k": 50}),
        (MITopK, {"k": 50}),
    ],
)
def test_filter_mask_unaffected_by_mutating_x_test(filter_cls, kwargs):
    view = ViewLoader().load("entropy")
    _held_family, _gw_fold, train_idx, _test_idx = next(
        iter(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
    )
    X_fold = view.X_tr[train_idx]
    y_fold = view.y_tr[train_idx]
    fam_fold = view.fam_tr[train_idx]
    fit_kwargs = {"family": fam_fold} if filter_cls is MFSSelector else {}

    selector1 = filter_cls(**kwargs)
    selector1.fit(X_fold, y_fold, **fit_kwargs)
    mask1 = selector1.mask_.copy()

    # Mutate the real X_test in place. fit() above took no X_test argument
    # at all, so this must have zero effect on a fresh fit of the same fold.
    rng = np.random.default_rng(0)
    view.X_te[:] = rng.random(view.X_te.shape)

    selector2 = filter_cls(**kwargs)
    selector2.fit(X_fold, y_fold, **fit_kwargs)
    mask2 = selector2.mask_

    assert np.array_equal(mask1, mask2), f"{filter_cls.__name__}.mask_ changed after mutating X_test"


def test_oracle_a_requires_explicit_reference_not_global_test():
    """OracleASelector must fail loudly without an explicit reference, never reach for a global X_test."""
    from effdim.filters import OracleASelector

    view = ViewLoader().load("entropy")
    with pytest.raises(ValueError):
        OracleASelector().fit(view.X_tr, view.y_tr)


# --------------------------------------------------------------------------- Phase 7 (audit B8)

from sklearn.model_selection import train_test_split

from effdim.models import make_preprocessing_pipeline


@pytest.mark.parametrize("view_name", ["entropy", "imported_dll"])
@pytest.mark.parametrize("filter_name", ["mfs", "df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr"])
def test_pipeline_end_to_end_unaffected_by_mutating_x_test(view_name, filter_name):
    """Full preprocessing pipeline (selector [+ scaler]) fitted the way E3 fits it.

    Covers L1LRSelector and the scaler, which the unit-level test above does
    not, and goes through make_preprocessing_pipeline exactly like
    experiments/pipeline_lofo_m1.py._prepare_fold.
    """
    view = ViewLoader().load(view_name)
    _hf, _gf, train_idx, test_idx = next(iter(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr)))
    fit_idx, _val_idx = train_test_split(train_idx, test_size=0.15, random_state=0, stratify=view.y_tr[train_idx])
    mfs_params = {"m": 2, "tau": 0.1, "delta": 0.05}

    def fit_once():
        prep = make_preprocessing_pipeline(view_name, filter_name, k=40, seed=0, mfs_params=mfs_params)
        fit_params = {"selector__family": view.fam_tr[fit_idx]} if filter_name == "mfs" else {}
        prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx], **fit_params)
        out = prep.transform(view.X_tr[test_idx])
        out = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
        return prep.named_steps["selector"].mask_.copy(), out

    mask1, xt1 = fit_once()
    rng = np.random.default_rng(0)
    if hasattr(view.X_te, "toarray"):
        from scipy import sparse

        view.X_te = sparse.csr_matrix(rng.random(view.X_te.shape))
    else:
        view.X_te[:] = rng.random(view.X_te.shape)
    mask2, xt2 = fit_once()

    assert np.array_equal(mask1, mask2), f"{filter_name}: selector mask changed after mutating X_test"
    assert np.allclose(xt1, xt2), f"{filter_name}: transformed held-out fold changed after mutating X_test"


def test_selector_runs_before_scaler_by_default_and_legacy_flag_restores_old_order():
    """Audit B4: presence tests (x != 0) must see raw values, so the selector comes first."""
    mfs_params = {"m": 2, "tau": 0.1, "delta": 0.05}
    new = make_preprocessing_pipeline("header", "mfs", mfs_params=mfs_params)
    old = make_preprocessing_pipeline("header", "mfs", mfs_params=mfs_params, legacy_order=True)
    assert [n for n, _ in new.steps] == ["selector", "scaler"]
    assert [n for n, _ in old.steps] == ["scaler", "selector"]
    # sparse views have no scaler in either order
    assert [n for n, _ in make_preprocessing_pipeline("imported_dll", "mfs", mfs_params=mfs_params).steps] == ["selector"]


def test_selector_first_removes_fake_zero_artifact_on_header():
    """With selector first, the MFS mask on header equals the mask computed on raw values."""
    from effdim.filters import MFSSelector

    view = ViewLoader().load("header")
    mfs_params = {"m": 2, "tau": 0.1, "delta": 0.05}
    prep = make_preprocessing_pipeline("header", "mfs", mfs_params=mfs_params)
    prep.fit(view.X_tr, view.y_tr, selector__family=view.fam_tr)
    raw = MFSSelector(**mfs_params).fit(view.X_tr, view.y_tr, family=view.fam_tr)
    assert np.array_equal(prep.named_steps["selector"].mask_, raw.mask_)
    legacy = make_preprocessing_pipeline("header", "mfs", mfs_params=mfs_params, legacy_order=True)
    legacy.fit(view.X_tr, view.y_tr, selector__family=view.fam_tr)
    # the legacy order is known to disagree on 5/84 header columns (bug #8)
    assert int((legacy.named_steps["selector"].mask_ != raw.mask_).sum()) == 5
