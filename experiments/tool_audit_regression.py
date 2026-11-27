"""T22 — regression check of ``effdim.audit`` against the frozen Moreira results (Phase 16, R4).

The audit module must reproduce, from the same inputs, the numbers the manuscript
already reports; otherwise it is not "the protocol packaged", it is a new analysis.

Three checks (pre-registered tolerances):

1. ``benign_batch_separability`` on the four views (benign rows: 1134 train-batch vs
   133 test-batch), point estimate only (``n_perm=0``): observed AUROC must match
   results/p7/t5_batch_null.csv within 0.003 for all 8 (view, classifier) cells.
   This fits the batch classifier on benign test rows -> registered post-hoc
   ``t22_audit_regression`` (no detector, no family labels, no selection).
2. ``per_family_auroc`` on the frozen results/m3_predictions.csv (filter none, seed 0,
   20 cells): headline "median over cells of per-family median" 0.992853, median
   pooled AUROC 0.912469, fraction of the 300 (cell, family) values below 0.9 = 0.22
   and below 0.5 = 0.046667 (results/p8/t11_per_family_summary.csv), |diff| < 1e-4.
   Re-read, nothing fitted.
3. ``threshold_decomposition`` with ``recover_threshold`` on the same predictions
   (all seeds, medians over seeds then over cells as T15): MCC deployed 0.648806,
   oracle shared 0.693341, calibration gain 0.029517, median family gain 0.131593
   (results/p11/t15_summary.csv), |diff| < 1e-4. Re-read, nothing fitted.

Output: results/p16/t22_audit_regression.csv (target, ours, reference, abs_diff, tol, pass).
Exit status 1 if any check fails.

Run: .env/bin/python experiments/tool_audit_regression.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import sparse

from effdim import audit
from effdim.experiment import ResultsWriter

logger = logging.getLogger(__name__)
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
OUT = Path("results/p16/t22_audit_regression.csv")


def check_batch(rows):
    from effdim.load import ViewLoader
    from effdim.posthoc import record

    t5 = pd.read_csv("results/p7/t5_batch_null.csv").set_index(["view", "classifier"])
    for vname in VIEWS:
        view = ViewLoader().load(vname); gw, gwt = view.y_tr == 0, view.y_te == 0
        if sparse.issparse(view.X_tr):
            X = sparse.vstack([sparse.csr_matrix(view.X_tr[gw]), sparse.csr_matrix(view.X_te[gwt])])
        else:
            X = np.vstack([view.X_tr[gw], view.X_te[gwt]])
        b = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        res = audit.benign_batch_separability(X, b, n_perm=0, seed=0).set_index("classifier")
        for clf in ("rf", "logreg"):
            ours, ref = float(res.loc[clf, "observed_auroc"]), float(t5.loc[(vname, clf), "observed_auroc"])
            rows.append({"check": "batch_auroc", "target": f"{vname}/{clf}", "ours": ours, "reference": ref, "tol": 0.003})
    record(name="t22_audit_regression",
           purpose="Regression check that effdim.audit.benign_batch_separability reproduces the T5 benign-only batch AUROC "
                   "(point estimates, no permutations) on the four views. Benign rows only; no detector; no family labels.",
           config_used={"views": VIEWS, "classifiers": ["rf", "logreg"], "n_perm": 0, "estimator": "effdim.audit.batch_estimator"},
           outputs=[str(OUT)], notes="Phase 16 R4.")


def check_per_family(rows, preds):
    p0 = preds[preds.seed == 0]
    per_cell_med, pooled, all_fam = [], [], []
    for (v, m), g in p0.groupby(["view", "model"]):
        tab, s = audit.per_family_auroc(g.y_true.to_numpy(), g.score.to_numpy(), g.family.to_numpy())
        per_cell_med.append(s["family_median_auroc"]); pooled.append(s["pooled_auroc"]); all_fam.append(tab["auroc"].to_numpy())
    a = np.concatenate(all_fam)
    t11 = pd.read_csv("results/p8/t11_per_family_summary.csv").set_index("statistic")["value"]
    for label, ours, key in (
        ("headline median of per-family medians", float(np.median(per_cell_med)), "headline: median over cells of per-family median"),
        ("median pooled AUROC", float(np.median(pooled)), "median pooled AUROC over cells"),
        ("fraction (cell, family) < 0.9", float((a < 0.9).mean()), "fraction of cells with AUROC < 0.9"),
        ("fraction (cell, family) < 0.5", float((a < 0.5).mean()), "fraction of cells with AUROC < 0.5"),
    ):
        rows.append({"check": "per_family", "target": label, "ours": ours, "reference": float(t11[key]), "tol": 1e-4})
    assert len(a) == 300


def check_threshold(rows, preds):
    cfg_rows, fam_rows = [], []
    for (v, m, s), g in preds.groupby(["view", "model", "seed"]):
        thr = audit.recover_threshold(g.score.to_numpy(), g.y_pred.to_numpy())
        summ, per_fam = audit.threshold_decomposition(g.y_true.to_numpy(), g.score.to_numpy(), g.family.to_numpy(), thr)
        cfg_rows.append({"view": v, "model": m, "seed": s, **summ})
        fam_rows.append(per_fam.assign(view=v, model=m, seed=s))
    cfg = pd.DataFrame(cfg_rows).groupby(["view", "model"]).median(numeric_only=True)
    famcfg = pd.concat(fam_rows).groupby(["view", "model"]).median(numeric_only=True)
    t15 = pd.read_csv("results/p11/t15_summary.csv").set_index("quantity")["value"]
    for label, ours, key in (
        ("MCC deployed", float(cfg["mcc_deployed"].median()), "Fixed-threshold: pooled MCC at the deployed threshold"),
        ("MCC oracle shared", float(cfg["mcc_oracle_shared"].median()), "Fixed-threshold: pooled MCC at the oracle pooled threshold"),
        ("calibration gain", float(cfg["calibration_gain"].median()), "CALIBRATION gain from moving the single threshold (oracle - deployed)"),
        ("median family gain", float(famcfg["delta_own_minus_deployed"].median()),
         "PER-FAMILY THRESHOLD gain (own threshold - deployed), median over families"),
    ):
        rows.append({"check": "threshold", "target": label, "ours": ours, "reference": float(t15[key]), "tol": 1e-4})


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rows: list[dict] = []
    preds = pd.read_csv("results/m3_predictions.csv"); preds = preds[preds["filter"] == "none"]
    check_per_family(rows, preds); check_threshold(rows, preds); check_batch(rows)
    df = pd.DataFrame(rows); df["abs_diff"] = (df.ours - df.reference).abs(); df["pass"] = df.abs_diff <= df.tol
    OUT.parent.mkdir(parents=True, exist_ok=True); ResultsWriter.write_summary(df, OUT)
    pd.set_option("display.width", 200); print(df.round(6).to_string(index=False))
    if not df["pass"].all():
        print("REGRESSION FAILED"); return 1
    print(f"all {len(df)} checks pass"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
