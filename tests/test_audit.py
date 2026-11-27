"""Tests for effdim.audit: synthetic sanity checks plus the Moreira regression table."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effdim import audit

ROOT = Path(__file__).resolve().parent.parent


def _synthetic(n0=60, n1=90, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(0, 1, (n0, d)); X1 = rng.normal(0, 1, (n1, d)); X1[:, 0] += 3.0
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
    fam = np.r_[np.zeros(n0), np.repeat([1, 2, 3], n1 // 3)].astype(int)
    scores = X[:, 0] + rng.normal(0, 0.3, len(y))
    return X, y, fam, scores


def test_batch_estimator_matches_t5():
    """The packaged estimator must be the one the manuscript used (Table 4)."""
    from experiments.rq3_batch_null_and_debug_ablation import _clf

    for name in ("rf", "logreg"):
        a, b = audit.batch_estimator(name, 0), _clf(name, 0)
        assert repr(a) == repr(b)
        assert {k: v for k, v in a.get_params(deep=True).items() if isinstance(v, (int, float, str, bool, type(None)))} == \
               {k: v for k, v in b.get_params(deep=True).items() if isinstance(v, (int, float, str, bool, type(None)))}


def test_benign_batch_separability_null_and_signal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 5)); b = np.r_[np.zeros(60), np.ones(60)].astype(int)
    out = audit.benign_batch_separability(X, b, n_perm=20, seed=0, models=("logreg",))
    assert set(out.columns) >= {"observed_auroc", "p_perm", "null_max"}
    assert 0.3 < out.observed_auroc.iloc[0] < 0.7 and out.p_perm.iloc[0] > 0.05
    X[b == 1, 0] += 4.0
    out2 = audit.benign_batch_separability(X, b, n_perm=20, seed=0, models=("logreg",))
    assert out2.observed_auroc.iloc[0] > 0.95 and out2.p_perm.iloc[0] == pytest.approx(1 / 21)


def test_per_family_auroc_shapes_and_summary():
    X, y, fam, s = _synthetic()
    tab, summ = audit.per_family_auroc(y, s, fam)
    assert list(tab.family) == [1, 2, 3] and (tab.n == 30).all()
    assert summ["n_families"] == 3 and summ["family_worst_auroc"] <= summ["family_median_auroc"] <= 1.0
    assert summ["pooled_auroc"] == pytest.approx(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, s))
    assert 0 <= summ["frac_families_below_0.5"] <= summ["frac_families_below_0.9"] <= 1


def test_threshold_decomposition_oracles_are_bounds():
    X, y, fam, s = _synthetic()
    summ, per_fam = audit.threshold_decomposition(y, s, fam, deployed_threshold=2.5)  # deliberately misplaced
    assert summ["mcc_oracle_shared"] >= summ["mcc_deployed"] - 1e-12
    assert summ["calibration_gain"] >= 0 and (per_fam.delta_own_minus_deployed >= -1e-12).all()
    assert summ["median_family_gain"] == pytest.approx(per_fam.delta_own_minus_deployed.median())


def test_recover_threshold_midpoint():
    s = np.array([0.1, 0.4, 0.6, 0.9]); pred = np.array([0, 0, 1, 1])
    assert audit.recover_threshold(s, pred) == pytest.approx(0.5)


def test_matched_random_removal_null_preserves_block_counts():
    cols = [f"h{i}" for i in range(6)] + [f"e{i}" for i in range(6)]
    blocks = {c: c[0] for c in cols}
    removed = ["h0", "h1", "e0"]
    calls = []

    def fit_eval(kept):
        calls.append(kept); return float(len(kept)) / len(cols) + 0.0  # deterministic statistic

    summ, draws = audit.matched_random_removal_null(fit_eval, cols, removed, n_draws=10, seed=3, blocks=blocks, match="block")
    assert summ["n_removed"] == 3 and summ["n_draws"] == 10 and 0 < summ["p_perm"] <= 1
    for d in draws.dropped:
        names = d.split(";"); assert len(names) == 3
        assert sum(n.startswith("h") for n in names) == 2 and sum(n.startswith("e") for n in names) == 1
        assert not set(names) & set(removed)


def test_lofo_vs_holdout_gap_paired():
    lofo = pd.DataFrame({"view": ["a", "b"], "model": ["rf", "rf"], "mcc": [0.9, 0.8], "auroc": [0.99, 0.95]})
    hold = pd.DataFrame({"view": ["b", "a"], "model": ["rf", "rf"], "mcc": [0.6, 0.7], "auroc": [0.9, 0.9]})
    g = audit.lofo_vs_holdout_gap(lofo, hold)
    assert g[g["view"] == "a"].gap_mcc.iloc[0] == pytest.approx(0.2) and g[g["view"] == "b"].gap_mcc.iloc[0] == pytest.approx(0.2)
    assert g.iloc[-1]["view"] == "__median__" and g.iloc[-1]["gap_auroc"] == pytest.approx(0.07)


def test_leave_k_families_out_rounds_match_t1():
    """The packaged rounds must be the ones experiments/rq2_leave_k_families_out.py ran."""
    from experiments.rq2_leave_k_families_out import lkfo_rounds

    rng = np.random.default_rng(4)
    y = np.r_[np.zeros(70), np.ones(130)].astype(int)
    fam = np.r_[np.zeros(70), rng.integers(1, 9, 130)].astype(int)
    for k in (1, 3):
        ours, ref = list(audit.leave_k_families_out_rounds(y, fam, k, n_iter=4)), list(lkfo_rounds(y, fam, k, 4))
        assert len(ours) == len(ref) > 0
        for a, b in zip(ours, ref):
            assert a[:4] == b[:4] and np.array_equal(a[4], b[4]) and np.array_equal(a[5], b[5])
            assert not set(fam[a[5]][y[a[5]] == 1]) & set(fam[a[4]][y[a[4]] == 1])  # held families never in training
    with pytest.raises(ValueError):
        next(audit.leave_k_families_out_rounds(y, fam, 8))


def test_duplicate_vectors_and_subgroups():
    from experiments.rq2_duplicate_vectors import signatures

    rng = np.random.default_rng(5)
    X = rng.integers(0, 3, (40, 6)).astype(float)
    X[30] = X[0]; X[31] = X[1]; X[32] = 0.0; X[5] = 0.0         # two vectors reused in batch 1, two all-zero rows
    batch = np.r_[np.zeros(30), np.ones(10)].astype(int)
    y = np.r_[np.zeros(15), np.ones(15), np.zeros(5), np.ones(5)].astype(int)
    assert np.array_equal(audit.row_signatures(X), signatures(X))
    from scipy import sparse as sp
    assert np.array_equal(audit.row_signatures(sp.csr_matrix(X)), signatures(sp.csr_matrix(X)))
    summ, seen = audit.duplicate_vectors(X, batch, y)
    assert summ["all_zero_rows"] == 2 and summ["test_rows_seen_in_train"] >= 3 and seen[:30].all()
    assert seen[30] and seen[31] and seen[32]
    pred = np.r_[np.zeros(30), [1, 0, 1, 0, 0, 1, 1, 1, 0, 1]].astype(int)
    tab = audit.subgroup_rates(y[batch == 1], pred[batch == 1], {"seen": seen[batch == 1], "none": np.zeros(10, bool)})
    r = tab.set_index("group")
    assert r.loc["seen", "n_benign"] == int(seen[30:35].sum()) and np.isnan(r.loc["none", "recall"])


def test_within_source_batch_separability():
    rng = np.random.default_rng(6)
    n = 160
    src = np.repeat(["shifted", "same", "tiny"], [80, 72, 8]); b = np.tile([0, 1], n // 2)
    X = rng.normal(size=(n, 5))
    X[(src == "shifted") & (b == 1), 0] += 4.0
    out = audit.within_source_batch_separability(X, b, src, min_per_side=5, n_perm=10, seed=0, models=("logreg",))
    r = out.set_index("source")
    assert r.loc["shifted", "observed_auroc"] > 0.9 and r.loc["same", "observed_auroc"] < 0.75 and r.loc["tiny", "skipped"]
    direct = audit.benign_batch_separability(X[src == "same"], b[src == "same"], n_perm=10, seed=0, models=("logreg",))
    assert r.loc["same", "observed_auroc"] == pytest.approx(direct.observed_auroc.iloc[0])
    comp = audit.benign_source_composition(src, b)
    assert comp.groupby("batch").share_of_batch.sum().round(12).eq(1).all()


def test_test_access_log_is_append_only(tmp_path):
    rec = audit.test_access_log(tmp_path / "manifest.json")
    rec(name="x", purpose="p", config_used={}, outputs=[]); rec(name="x", purpose="p", config_used={}, outputs=[])
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert [a["run_index"] for a in m["analyses"]] == [1, 2] and all(a["used_for_model_selection"] is False for a in m["analyses"])
    assert "primary_m3" not in m  # a foreign dataset's registry does not claim the Moreira M3 run


def test_moreira_regression_table():
    """results/p16/t22_audit_regression.csv is produced by experiments/tool_audit_regression.py."""
    path = ROOT / "results/p16/t22_audit_regression.csv"
    if not path.exists():
        pytest.skip("run experiments/tool_audit_regression.py first")
    df = pd.read_csv(path)
    assert len(df) == 16 and df["pass"].all(), df[~df["pass"]]


def test_moreira_extensions_regression_table():
    """results/p18/t37_audit_extensions_regression.csv is produced by experiments/tool_audit_extensions_regression.py."""
    path = ROOT / "results/p18/t37_audit_extensions_regression.csv"
    if not path.exists():
        pytest.skip("run experiments/tool_audit_extensions_regression.py first")
    df = pd.read_csv(path)
    assert set(df.check) == {"lkfo", "k_gap", "duplicates", "subgroups"} and df["pass"].all(), df[~df["pass"]]


def test_audit_split_cli_smoke(tmp_path):
    """End-to-end run of experiments/audit_split.py on a tiny synthetic split (no external deps)."""
    import subprocess, sys
    rng = np.random.default_rng(0)
    n0, n1 = 80, 120
    X = rng.normal(size=(n0 + n1, 6)); X[n0:, 0] += 3.0
    y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
    batch = rng.integers(0, 2, n0 + n1); fam = np.r_[np.zeros(n0), rng.integers(1, 5, n1)].astype(int)
    source = np.where(np.arange(n0 + n1) % 2 == 0, "a", "b")
    for name, arr in (("X", X), ("y", y), ("batch", batch), ("fam", fam), ("source", source)):
        np.save(tmp_path / f"{name}.npy", arr)
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "experiments/audit_split.py"), "--X", str(tmp_path / "X.npy"), "--y", str(tmp_path / "y.npy"),
           "--batch", str(tmp_path / "batch.npy"), "--family", str(tmp_path / "fam.npy"), "--out-dir", str(out),
           "--models", "logreg", "--n-perm", "5", "--lofo", "--lofo-max-families", "2", "--lofo-benign-folds", "2",
           "--removed-cols", "col_1,col_2", "--n-draws", "3", "--ablation-model", "logreg", "--dataset-name", "synthetic",
           "--source", str(tmp_path / "source.npy"), "--source-min-per-side", "5", "--lofo-k", "2", "--lofo-k-iter", "2",
           "--lofo-k-benign-folds", "2", "--val-size", "0.15"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("holdout_metrics.csv", "per_family.csv", "threshold.csv", "batch.csv", "lofo.csv", "gap.csv", "ablation_null.csv",
              "duplicates.csv", "subgroups.csv", "sources.csv", "batch_by_source.csv", "lkfo.csv", "gap_k.csv",
              "manifest.json", "audit_report.md"):
        assert (out / f).exists(), f
    report = (out / "audit_report.md").read_text()
    assert "## Benign-only batch separability" in report and "## Leave-2-families-out" in report
    assert "within each source" in report and "## Held-out subgroups" in report
    lk = pd.read_csv(out / "lkfo.csv")
    assert len(lk) == 2 * 2 and (lk.k == 2).all() and lk.held_families.str.count(r"\|").eq(1).all()
