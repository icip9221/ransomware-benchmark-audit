"""T34 — the remaining quantities the peer review asked for, all from stored files (Phase 17).

Pure re-read: nothing is fitted; the only test-derived inputs are saved predictions
(results/m3_predictions.csv via T15/T27 outputs) and the BODMAS prediction files of E9.

(1) Draw-level TOST for the two training-only pooling contrasts (review M8). T13/T19
    tested the 400 draw x view x model cells as if independent (p_TOST < 0.0001). Here
    each of the twenty family draws contributes one value, the mean over its twenty
    view x model cells, and TOST (margin 0.02 AUROC) runs on the twenty draw means.
(2) Partial AUROC on BODMAS (review section 4, "Metrics"): standardised partial AUROC up
    to FPR 0.01 (McClish; sklearn roc_auc_score(max_fpr=0.01)) for every split and model,
    full feature vector without time fields, median over seeds (and S2 repeats).
(3) Interval for the smallest-family worst AUROC on BODMAS (review section 9: "0.943 (six
    samples)"): percentile bootstrap (2,000; default_rng(20261004)) of that family's AUROC,
    resampling its ransomware and the split's benign rows, for each stored seed.
(4) Spread behind Table 3 (review section 10): the interquartile range across the twenty
    configurations of every row of Table 3, recomputed from T15's per-seed and per-family
    files exactly as T15 forms the medians.
(5) Balanced accuracy at the default rule (review section 4): median and range over the
    twenty configurations, from T27's per-configuration file.

Outputs (results/p17/): t34_draw_tost.csv, t34_bodmas_pauc.csv, t34_small_family_ci.csv,
t34_table3_iqr.csv, t34_balanced_accuracy.csv

Run: .env/bin/python experiments/review1_residual_quantities.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from effdim.experiment import ResultsWriter
from experiments.stats_equivalence_mixedlm import tost

OUT = Path("results/p17")


def draw_tost():
    t = pd.read_csv("results/p8/t13_pooling_isolation.csv")
    rows = []
    b = t[t.leg == "B_traindiv"].pivot_table(index=["view", "iter", "model"], columns="regime", values="auroc", aggfunc="mean")
    d = (b["train10"] - b["train24"]).groupby(level="iter").mean()
    rows.append({"contrast": "training diversity (10 vs 24 families)", "unit": "family draw", **tost(d.to_numpy(), 0.02)})
    a = t[t.leg == "A_pooling"].dropna(subset=["perfam_auroc_median", "pooled_auroc"])
    d = (a.perfam_auroc_median - a.pooled_auroc).groupby(a["iter"]).mean()
    rows.append({"contrast": "pooling (separate minus pooled)", "unit": "family draw", **tost(d.to_numpy(), 0.02)})
    return pd.DataFrame(rows)


def bodmas_pauc():
    rows = []
    for f in sorted(Path("results/p16/e9_predictions").glob("*_minus_time.csv")):
        split = f.stem.rsplit("_r", 1)[0]
        rep = int(f.stem.rsplit("_r", 1)[1].split("_")[0])
        p = pd.read_csv(f)
        for (m, s), g in p.groupby(["model", "seed"]):
            rows.append({"split": split, "repeat": rep, "model": m, "seed": s,
                         "pauc_fpr01": roc_auc_score(g.y_true, g.score, max_fpr=0.01),
                         "auroc": roc_auc_score(g.y_true, g.score)})
    d = pd.DataFrame(rows)
    return d.groupby(["split", "model"])[["pauc_fpr01", "auroc"]].median().reset_index()


def small_family_ci():
    pf = pd.read_csv("results/p16/e9_per_family.csv")
    pf = pf[pf.feature_set == "minus_time"]
    med = pf.groupby(["split", "model", "family"]).agg(auroc=("auroc", "median"), n=("n", "first")).reset_index()
    worst = med.sort_values("auroc").iloc[0]
    preds = pd.read_csv(f"results/p16/e9_predictions/{worst.split}_r0_minus_time.csv")
    rng = np.random.default_rng(20261004)
    rows = []
    for s, g in preds[preds.model == worst.model].groupby("seed"):
        pos = g[(g.y_true == 1) & (g.family == worst.family)].score.to_numpy()
        neg = g[g.y_true == 0].score.to_numpy()
        obs = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
        boots = []
        for _ in range(2000):
            bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
            boots.append((bp[:, None] > bn[None, :]).mean() + 0.5 * (bp[:, None] == bn[None, :]).mean())
        rows.append({"split": worst.split, "model": worst.model, "family": worst.family, "n_ransomware": len(pos),
                     "n_benign": len(neg), "seed": s, "auroc": obs,
                     "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))})
    return pd.DataFrame(rows)


def table3_iqr():
    d = pd.read_csv("results/p11/t15_threshold_vs_ranking.csv")
    f = pd.read_csv("results/p11/t15_per_family_thresholds.csv")
    cfg = d.groupby(["view", "model"]).median(numeric_only=True)
    fam = f.groupby(["view", "model"]).median(numeric_only=True)
    items = [("Pooled AUROC", cfg.auroc_pooled), ("Median-family AUROC", cfg.auroc_family_median),
             ("Macro-family AUROC", cfg.auroc_family_macro), ("Worst-family AUROC", cfg.auroc_family_min),
             ("MCC at the default threshold", cfg.mcc_deployed), ("MCC at the optimal shared threshold", cfg.mcc_oracle_pooled),
             ("Gain from shared-threshold optimisation", cfg.calibration_gain_mcc),
             ("Gain from family-specific thresholds", fam.delta_own_minus_deployed)]
    return pd.DataFrame([{"quantity": q, "median": float(s.median()), "q25": float(s.quantile(0.25)),
                          "q75": float(s.quantile(0.75)), "min": float(s.min()), "max": float(s.max())} for q, s in items])


def balanced_accuracy():
    t = pd.read_csv("results/p17/t27_holdout_cluster_ci.csv")
    b = t[t.metric == "balanced_accuracy"]
    return pd.DataFrame([{"median": float(b.point.median()), "min": float(b.point.min()), "max": float(b.point.max()),
                          "header_rf": float(b[(b.view == "header") & (b.model == "rf")].point.iloc[0]),
                          "header_rf_lo": float(b[(b.view == "header") & (b.model == "rf")].ci_lo.iloc[0]),
                          "header_rf_hi": float(b[(b.view == "header") & (b.model == "rf")].ci_hi.iloc[0])}])


def main():
    for name, fn in (("t34_draw_tost", draw_tost), ("t34_bodmas_pauc", bodmas_pauc), ("t34_small_family_ci", small_family_ci),
                     ("t34_table3_iqr", table3_iqr), ("t34_balanced_accuracy", balanced_accuracy)):
        df = fn()
        ResultsWriter.write_summary(df, OUT / f"{name}.csv")
        print(f"== {name}\n{df.round(4).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
