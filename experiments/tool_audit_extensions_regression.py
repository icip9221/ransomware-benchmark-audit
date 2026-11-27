"""T37 — regression check of the audit-tool extensions against the stored Moreira results.

Why
---
The reporting protocol (manuscript Section 6.1) gained items after the two review rounds:
the comparator that holds out as many families as the test, duplicate vectors and empty-
feature subgroups, and the benign batch test within one source. ``experiments/audit_split.py``
and ``effdim.audit`` now implement them. As for T22, the packaged code must reproduce the
numbers the manuscript already reports, or it is a new analysis rather than the protocol.

No check here fits or scores on the official test partition, so nothing is registered in
results/m3_posthoc/manifest.json:

1. ``lkfo`` (TRAINING partition only, fitted). ``audit_split.lkfo_fold`` on the rounds of
   ``audit.leave_k_families_out_rounds`` (k = 15, 20 draws x 5 benign folds) with the
   manuscript's settings (--val-size 0.15; min-max scaling for header, none for imported_dll)
   must reproduce results/p7/t1_lkfo.csv fold by fold: header with logreg and lightgbm
   (seed 0), imported_dll with logreg. MCC, recall and FPR exactly (tolerance 1e-9); AUROC
   within 1e-3, because the tool ranks by predicted probability and T1 by the decision
   function, which can tie when probabilities saturate.
2. ``k_gap`` (re-read). ``audit.lofo_vs_holdout_gap`` on the stored T1 k = 15 folds and
   results/m3_results.csv must give the paired median gap of results/p18/t35_k15_summary.csv
   (0.095), |diff| < 1e-4.
3. ``duplicates`` (re-read of train and test feature rows; descriptive, nothing fitted, as
   the T29 table stage). ``audit.duplicate_vectors`` per view must equal
   results/p17/t29_integrity.csv in every column.
4. ``subgroups`` (re-read of results/m3_predictions.csv, nothing fitted, as the T29 holdout
   stage). ``audit.subgroup_rates`` on rows seen / not seen in training must give the seed
   medians of results/p17/t29_holdout_seen.csv, |diff| < 1e-9.

The within-source batch test (T36) fits on benign test rows and is therefore NOT rerun here;
``tests/test_audit.py`` checks it on synthetic data and that it calls
``benign_batch_separability`` exactly as T36 did.

Output: results/p18/t37_audit_extensions_regression.csv (check, target, ours, reference,
abs_diff, tol, pass). Exit status 1 if any check fails.

Run: env/bin/python experiments/tool_audit_extensions_regression.py --n-jobs 10
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from effdim import audit
from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from experiments.audit_split import lkfo_fold

logger = logging.getLogger(__name__)
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
OUT = Path("results/p18/t37_audit_extensions_regression.csv")
LKFO_CELLS = [("header", "minmax", ["logreg", "lightgbm"]), ("imported_dll", "none", ["logreg"])]


def check_lkfo(rows, loader, n_jobs):
    t1 = pd.read_csv("results/p7/t1_lkfo.csv")
    for v, scaler, models in LKFO_CELLS:
        view = loader.load(v)
        rounds = list(audit.leave_k_families_out_rounds(view.y_tr, view.fam_tr, 15, n_iter=20, n_benign_folds=5))
        ms = [(m, 0) for m in models]
        res = Parallel(n_jobs=n_jobs)(delayed(lkfo_fold)(view.X_tr, view.y_tr, *r, ms, scaler, 0.15) for r in rounds)
        ours = pd.DataFrame([row for fold in res for row in fold]).rename(columns={"benign_fold": "gw_fold"})
        ref = t1[(t1.view == v) & (t1.k == 15) & (t1.seed == 0) & t1.model.isin(models)]
        m = ours.merge(ref, on=["iter", "gw_fold", "model"], suffixes=("", "_t1"), validate="one_to_one")
        assert len(m) == len(ours) == len(ref) == 100 * len(models), (len(m), len(ours), len(ref))
        assert (m.held_families == m.held_families_t1).all() and (m.n_test == m.n_test_t1).all()
        for model in models:
            g = m[m.model == model]
            for metric, tol in (("mcc", 1e-9), ("recall", 1e-9), ("fpr", 1e-9), ("auroc", 1e-3)):
                d = (g[metric] - g[f"{metric}_t1"]).abs()
                rows.append({"check": "lkfo", "target": f"{v}/{model}/{metric} (max over 100 folds)",
                             "ours": float(g[metric].median()), "reference": float(g[f"{metric}_t1"].median()),
                             "abs_diff": float(d.max()), "tol": tol})
        logger.info("lkfo %s: %d folds compared", v, len(m))


def check_k_gap(rows):
    t1 = pd.read_csv("results/p7/t1_lkfo.csv")
    lk = t1[t1.k == 15].groupby(["view", "model"]).mcc.median().reset_index()
    m3 = pd.read_csv("results/m3_results.csv"); m3 = m3[m3["filter"] == "none"]
    hold = m3.groupby(["view", "model"]).mcc.median().reset_index()
    g = audit.lofo_vs_holdout_gap(lk, hold, metrics=("mcc",))
    ref = pd.read_csv("results/p18/t35_k15_summary.csv").set_index("quantity")
    ours = float(g.iloc[-1]["gap_mcc"])
    rows.append({"check": "k_gap", "target": "paired median gap, leave-15-families-out minus holdout", "ours": ours,
                 "reference": float(ref.loc["gap_k15", "median"]), "abs_diff": abs(ours - float(ref.loc["gap_k15", "median"])),
                 "tol": 1e-4})


def check_duplicates(rows, loader):
    t29 = pd.read_csv("results/p17/t29_integrity.csv").set_index("view")
    seen_by_view = {}
    for v in VIEWS:
        d = loader.load(v)
        from scipy import sparse
        X = sparse.vstack([sparse.csr_matrix(d.X_tr), sparse.csr_matrix(d.X_te)]) if sparse.issparse(d.X_tr) \
            else np.vstack([d.X_tr, d.X_te])
        batch = np.r_[np.zeros(len(d.y_tr)), np.ones(len(d.y_te))].astype(int)
        summ, seen = audit.duplicate_vectors(X, batch, np.r_[d.y_tr, d.y_te], np.r_[d.fam_tr, d.fam_te])
        for col in t29.columns:
            ours, ref = float(summ[col]), float(t29.loc[v, col])
            rows.append({"check": "duplicates", "target": f"{v}/{col}", "ours": ours, "reference": ref,
                         "abs_diff": abs(ours - ref), "tol": 1e-9})
        seen_by_view[v] = pd.Series(seen[len(d.y_tr):], index=d.ids_te)
    return seen_by_view


def check_subgroups(rows, seen_by_view):
    pred = pd.read_csv("results/m3_predictions.csv"); pred = pred[pred["filter"] == "none"]
    ref = pd.read_csv("results/p17/t29_holdout_seen.csv").set_index(["view", "model"])
    for (v, model), g in pred.groupby(["view", "model"]):
        per_seed = []
        for _, gs in g.groupby("seed"):
            s = gs.id.map(seen_by_view[v]).to_numpy(bool)
            t = audit.subgroup_rates(gs.y_true.to_numpy(), gs.y_pred.to_numpy(), {"seen": s, "unseen": ~s}).set_index("group")
            per_seed.append({"recall_seen": t.loc["seen", "recall"], "recall_unseen": t.loc["unseen", "recall"],
                             "fpr_seen": t.loc["seen", "fpr"], "fpr_unseen": t.loc["unseen", "fpr"],
                             "n_rw_seen": t.loc["seen", "n_malware"], "n_bn_seen": t.loc["seen", "n_benign"]})
        med = pd.DataFrame(per_seed).median()
        for col, ours in med.items():
            r = float(ref.loc[(v, model), col])
            both_nan = np.isnan(ours) and np.isnan(r)
            rows.append({"check": "subgroups", "target": f"{v}/{model}/{col}", "ours": float(ours), "reference": r,
                         "abs_diff": 0.0 if both_nan else abs(float(ours) - r), "tol": 1e-9})


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args(argv)
    loader = ViewLoader(); rows: list[dict] = []
    check_k_gap(rows)
    seen = check_duplicates(rows, loader)
    check_subgroups(rows, seen)
    check_lkfo(rows, loader, a.n_jobs)
    df = pd.DataFrame(rows); df["pass"] = df.abs_diff <= df.tol
    ResultsWriter.write_summary(df, OUT)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(df.groupby("check").agg(n=("pass", "size"), passed=("pass", "sum"), max_abs_diff=("abs_diff", "max")).to_string())
    if not df["pass"].all():
        print(df[~df["pass"]].to_string(index=False)); print("REGRESSION FAILED"); return 1
    print(f"all {len(df)} checks pass"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
