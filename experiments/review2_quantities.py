"""T35 — quantities asked for by the second review.

Pure re-read: nothing is fitted. Inputs are stored LOFO fold logs (results/e3/, train only), the
leave-k-families-out summary (T1, train only), the saved primary holdout predictions
(results/m3_predictions.csv, re-read), the stored results of the reproduced detector (T33) and of
T25, and the file names of the benign samples in the released header CSV.

(A) Major 2 — family-count-matched reference. Per unfiltered configuration: LOFO MCC (k = 1),
    leave-15-families-out MCC (k = 15, training data only) and holdout MCC; the paired gaps
    k1 - holdout and k15 - holdout; their medians, IQR and number of positive gaps.
(B) Major 3 — recall / FPR decomposition at the default decision rule. The e3 fold logs store
    MCC and F1 but not recall and FPR. With the fold's class counts known (P = size of the
    held-out training family, N = n_test - P), TP and FP are recovered exactly as the unique
    integer pair that reproduces both stored MCC and F1 (asserted to 1e-9). LOFO recall/FPR are
    medians over fold x seed rows, as LOFO MCC is; holdout recall/FPR are seed medians from the
    saved predictions. The same for the reproduced detector (T33 stores LOFO recall/FPR; holdout
    from t33_holdout.csv). Descriptive Spearman correlation, over the twenty configurations,
    between the FPR change and the view's benign-only batch AUROC (random forest, Table 6).
(C) Major 4 — benign source composition by partition, from file names only: names ending in
    ".paf.exe" are PortableApps packages; names containing "setup" or "install" are installers;
    the rest (Windows system binaries and no-install tools in the samples inspected) "other".
    A file-name heuristic, not documented provenance; the per-file labels are written out for
    T36 and for inspection.
(D) Minor 15 — spread of the reproduced detector's published-protocol metrics over its ten
    repetitions (weighted average per repetition, weights = family test-set size as in T33).
(E) Question 1 — number of training ransomware families per draw of T25's family null.

Outputs (results/p18/): t35_k15_gap.csv, t35_k15_summary.csv, t35_recall_fpr.csv,
t35_recall_fpr_summary.csv, t35_benign_sources.csv, t35_benign_source_counts.csv,
t35_moreira_spread.csv, t35_t25_families.csv

Run: .env/bin/python experiments/review2_quantities.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from effdim.experiment import ResultsWriter

OUT = Path("results/p18")
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
MODELS = ["knn", "lightgbm", "linsvc", "logreg", "rf"]
BATCH_RF = {"header": 0.964, "entropy": 0.957, "imported_dll": 0.924, "function_call": 0.923}   # Table 6 (t5_batch_null)


def k15_gap():
    t = pd.read_csv("results/p7/t1_lkfo_summary.csv")
    d = t[["view", "model", "mcc_k1", "mcc_k15", "m3_mcc", "fpr_k1", "fpr_k15", "m3_fpr"]].copy()
    d["gap_k1"] = d.mcc_k1 - d.m3_mcc
    d["gap_k15"] = d.mcc_k15 - d.m3_mcc
    d["within_training_drop"] = d.mcc_k1 - d.mcc_k15
    rows = []
    for c in ["mcc_k1", "mcc_k15", "m3_mcc", "gap_k1", "gap_k15", "within_training_drop"]:
        s = d[c]
        rows.append({"quantity": c, "median": s.median(), "q25": s.quantile(.25), "q75": s.quantile(.75),
                     "min": s.min(), "max": s.max(), "n_positive": int((s > 0).sum()), "n": len(s)})
    return d, pd.DataFrame(rows)


def _solve(P, N, mcc, f1):
    tp = np.arange(P + 1)[:, None].astype(float)
    fp = np.arange(N + 1)[None, :].astype(float)
    fn, tn = P - tp, N - fp
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    m = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
    f = np.where(2 * tp + fp + fn > 0, 2 * tp / np.where(2 * tp + fp + fn > 0, 2 * tp + fp + fn, 1), 0.0)
    err = np.abs(m - mcc) + np.abs(f - f1)
    i, j = np.unravel_index(np.argmin(err), err.shape)
    assert err[i, j] < 1e-9, (P, N, mcc, f1, err[i, j])
    return i / P, j / N


def recall_fpr():
    hdr = pd.read_csv("dataset/CSVs/Individual/header.csv", usecols=["ID", "family"])
    test_ids = set(pd.read_csv("results/m3_predictions.csv", usecols=["id"]).id.unique())
    fam_size = hdr[(~hdr.ID.isin(test_ids)) & (hdr.family > 0)].family.value_counts()
    rows = []
    for v in VIEWS:
        for mo in MODELS:
            e = pd.read_csv(f"results/e3/{v}_none_{mo}.csv")
            e = e[e.error.isna()] if "error" in e else e
            rec, fpr = [], []
            for r in e.itertuples():
                P = int(fam_size[r.held_family]); N = int(r.n_test) - P
                a, b = _solve(P, N, r.mcc, r.f1_rw)
                rec.append(a); fpr.append(b)
            rows.append({"view": v, "model": mo, "lofo_mcc": e.mcc.median(), "lofo_recall": float(np.median(rec)),
                         "lofo_fpr": float(np.median(fpr)), "n_fold_rows": len(e)})
    lo = pd.DataFrame(rows)
    p = pd.read_csv("results/m3_predictions.csv")
    p = p[p["filter"] == "none"]
    hs = []
    for (v, mo, s), g in p.groupby(["view", "model", "seed"]):
        rw, bn = g[g.y_true == 1], g[g.y_true == 0]
        hs.append({"view": v, "model": mo, "seed": s, "recall": (rw.y_pred == 1).mean(), "fpr": (bn.y_pred == 1).mean()})
    ho = pd.DataFrame(hs).groupby(["view", "model"])[["recall", "fpr"]].median().rename(
        columns={"recall": "holdout_recall", "fpr": "holdout_fpr"}).reset_index()
    d = lo.merge(ho, on=["view", "model"])
    d["d_recall"] = d.holdout_recall - d.lofo_recall
    d["d_fpr"] = d.holdout_fpr - d.lofo_fpr
    d["batch_auroc_rf"] = d.view.map(BATCH_RF)
    # reproduced detector (T33): LOFO recall/FPR stored per fold; holdout per repeat
    t = pd.read_csv("results/p17/t33_lofo.csv"); h = pd.read_csv("results/p17/t33_holdout.csv")
    d = pd.concat([d, pd.DataFrame([{"view": "combined (published detector)", "model": "soft-voting LR+RF+XGB",
                                     "lofo_mcc": t.mcc.median(), "lofo_recall": t.recall.median(), "lofo_fpr": t.fpr.median(),
                                     "n_fold_rows": len(t), "holdout_recall": h.recall.median(), "holdout_fpr": h.fpr.median(),
                                     "d_recall": h.recall.median() - t.recall.median(), "d_fpr": h.fpr.median() - t.fpr.median(),
                                     "batch_auroc_rf": 0.966}])], ignore_index=True)
    inst = d.iloc[:20]
    rho, pv = spearmanr(inst.d_fpr, inst.batch_auroc_rf)
    summ = pd.DataFrame([
        {"quantity": "median recall change (holdout - LOFO), 20 configurations", "value": inst.d_recall.median()},
        {"quantity": "median FPR change (holdout - LOFO), 20 configurations", "value": inst.d_fpr.median()},
        {"quantity": "configurations with FPR change > recall loss", "value": int((inst.d_fpr > -inst.d_recall).sum())},
        {"quantity": "Spearman rho, FPR change vs view batch AUROC (descriptive, 4 distinct views)", "value": rho},
        {"quantity": "Spearman p (nominal)", "value": pv},
    ])
    return d, summ


def benign_sources():
    hdr = pd.read_csv("dataset/CSVs/Individual/header.csv", usecols=["ID", "filename", "family"])
    test_ids = set(pd.read_csv("results/m3_predictions.csv", usecols=["id"]).id.unique())
    b = hdr[hdr.family == 0].copy()
    b["partition"] = np.where(b.ID.isin(test_ids), "test", "train")

    def cat(n):
        n = str(n).lower()
        if n.endswith(".paf.exe"):
            return "portableapps"
        if re.search(r"setup|install", n):
            return "installer"
        return "other"
    b["source_heuristic"] = b.filename.map(cat)
    counts = pd.crosstab(b.partition, b.source_heuristic).reset_index()
    return b[["ID", "partition", "source_heuristic", "filename"]], counts


def moreira_spread():
    d = pd.read_csv("results/p17/t33_dnrf_test.csv")
    rows = []
    for r, g in d.groupby("repeat"):
        w = g.n_rw + g.n_gw
        rows.append({"repeat": r, **{k: float((g[k] * w).sum() / w.sum()) for k in ["accuracy", "precision", "recall", "f1"]}})
    per = pd.DataFrame(rows)
    return pd.DataFrame([{"metric": k, "mean": per[k].mean(), "sd": per[k].std(ddof=1), "min": per[k].min(), "max": per[k].max()}
                         for k in ["accuracy", "precision", "recall", "f1"]])


def t25_families():
    d = pd.read_csv("results/p17/t25_dead_null_draws.csv")
    d = d[d["null"] == "family"].drop_duplicates(["draw"])
    s = d.n_rw_families
    return pd.DataFrame([{"null": "family", "draws": len(s), "median_families": s.median(), "min": s.min(), "max": s.max(),
                          "share_draws_with_15_families": float((s == 15).mean())}])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g, gs = k15_gap()
    rf, rfs = recall_fpr()
    bs, bc = benign_sources()
    for name, df in (("t35_k15_gap", g), ("t35_k15_summary", gs), ("t35_recall_fpr", rf), ("t35_recall_fpr_summary", rfs),
                     ("t35_benign_sources", bs), ("t35_benign_source_counts", bc), ("t35_moreira_spread", moreira_spread()),
                     ("t35_t25_families", t25_families())):
        ResultsWriter.write_summary(df, OUT / f"{name}.csv")
        if name != "t35_benign_sources":
            print(f"== {name}\n{df.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
