"""T15 — separate the ranking effect from the threshold effect (Phase 11; work package 4).

Section 5.3 measures the cost of "serving fifteen novel families with one
threshold" in **AUROC**, and the Discussion then calls it a *calibration*
problem. Those two things cannot both be right: AUROC is computed over every
possible threshold, so it is blind to where the operating point is placed. An
AUROC difference between per-family and pooled evaluation says that mixing
family-specific score distributions into one global ranking costs ranking
quality; it says nothing about calibration. T13's Leg A likewise fixes "one
model, one threshold" in its design and then reports the result in AUROC, where
the threshold clause is inert.

This script reports the two quantities separately, from the same frozen
predictions, so each claim is made with a statistic that can support it:

  Threshold-free (ranking)      pooled AUROC, macro/median/min per-family AUROC.
                                The per-family-minus-pooled gap is a statement
                                about ranking across families, not calibration.

  Fixed-threshold (calibration) MCC, recall, FPR under three operating points:
                                `deployed`      the threshold M3 actually used,
                                                recovered from the frozen y_pred;
                                `oracle_pooled` one threshold, chosen on test
                                                labels to maximise pooled MCC;
                                `oracle_family` each family gets its own
                                                threshold, chosen on test labels.
                                Both oracles are upper bounds and are reported as
                                such -- they are infeasible in deployment.

The decomposition the paper should quote for "one threshold for fifteen
families" is then, per family f (family f's ransomware against the shared 133
test goodware):

    delta_f = MCC_f(its own best threshold) - MCC_f(the deployed threshold)

which is a threshold statistic, measured on a threshold metric. A pooled
per-family-threshold MCC is deliberately NOT computed: goodware carries no
family, so there is no principled way to assign it a per-family operating point.

Pure re-read of `results/m3_predictions.csv` -- nothing is fitted, the test set
is not re-scored, and no post-hoc manifest entry is added (it is still an
adaptive query, and is counted as one in the inventory in Appendix B).

Outputs: results/p11/t15_threshold_vs_ranking.csv   (per view x model x seed)
         results/p11/t15_per_family_thresholds.csv  (per view x model x family)
         results/p11/t15_summary.csv                (the decomposition)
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
from sklearn.metrics import matthews_corrcoef, roc_auc_score

logger = logging.getLogger(__name__)


def recover_threshold(g: pd.DataFrame) -> float:
    """The operating point M3 used, bracketed by the frozen y_pred labels."""
    pos = g.loc[g.y_pred == 1, "score"]
    neg = g.loc[g.y_pred == 0, "score"]
    if pos.empty:
        return float(neg.max()) + 1e-9
    if neg.empty:
        return float(pos.min())
    return (float(pos.min()) + float(neg.max())) / 2.0


def best_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Threshold maximising MCC on these labels. An oracle: it reads y."""
    cand = np.unique(s)
    if len(cand) > 400:                      # keep it O(400) per call
        cand = np.quantile(s, np.linspace(0, 1, 400))
    best_t, best_m = float(cand[0]), -2.0
    for t in cand:
        m = matthews_corrcoef(y, (s >= t).astype(int))
        if m > best_m:
            best_t, best_m = float(t), float(m)
    return best_t, best_m


def at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    p = (s >= t).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    return {
        "mcc": float(matthews_corrcoef(y, p)) if len(np.unique(p)) > 1 or len(np.unique(y)) > 1 else 0.0,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
        "specificity": tn / (fp + tn) if fp + tn else np.nan,
    }


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--filter", default="none")
    p.add_argument("--out-dir", type=Path, default=Path("results/p11"))
    args = p.parse_args(argv)

    pred = pd.read_csv(args.predictions)
    pred = pred[pred["filter"] == args.filter]
    logger.info("re-reading %d rows, filter=%s", len(pred), args.filter)

    rows, fam_rows = [], []
    for (view, model, seed), g in pred.groupby(["view", "model", "seed"]):
        y = g["y_true"].to_numpy()
        s = g["score"].to_numpy()
        gw = g["y_true"] == 0

        t_dep = recover_threshold(g)
        t_orc, _ = best_threshold(y, s)

        row = {"view": view, "model": model, "seed": seed,
               "auroc_pooled": float(roc_auc_score(y, s))}

        # ---- threshold-free: per-family ranking ----
        fam_auc = []
        for fam, fg in g[g.y_true == 1].groupby("family"):
            yy = np.r_[np.ones(len(fg)), np.zeros(int(gw.sum()))]
            ss = np.r_[fg["score"].to_numpy(), g.loc[gw, "score"].to_numpy()]
            fam_auc.append(float(roc_auc_score(yy, ss)))

            # ---- fixed-threshold, per family: shared vs own operating point ----
            m_dep = at_threshold(yy, ss, t_dep)["mcc"]
            t_own, m_own = best_threshold(yy, ss)
            fam_rows.append({"view": view, "model": model, "seed": seed, "family": int(fam),
                             "n_rw": len(fg), "auroc": fam_auc[-1],
                             "mcc_deployed": m_dep, "mcc_own_threshold": m_own,
                             "delta_own_minus_deployed": m_own - m_dep,
                             "thr_deployed": t_dep, "thr_own": t_own})

        fam_auc = np.asarray(fam_auc)
        row.update({"auroc_family_macro": float(fam_auc.mean()),
                    "auroc_family_median": float(np.median(fam_auc)),
                    "auroc_family_min": float(fam_auc.min()),
                    "ranking_gap_family_minus_pooled": float(np.median(fam_auc)) - row["auroc_pooled"]})

        # ---- fixed-threshold, pooled ----
        for name, t in (("deployed", t_dep), ("oracle_pooled", t_orc)):
            for k, v in at_threshold(y, s, t).items():
                row[f"{k}_{name}"] = v
        row["thr_deployed"] = t_dep
        row["thr_oracle_pooled"] = t_orc
        row["calibration_gain_mcc"] = row["mcc_oracle_pooled"] - row["mcc_deployed"]
        rows.append(row)

    d = pd.DataFrame(rows)
    f = pd.DataFrame(fam_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out_dir / "t15_threshold_vs_ranking.csv", index=False)
    f.to_csv(args.out_dir / "t15_per_family_thresholds.csv", index=False)

    # ---- the decomposition, aggregated over configurations ----
    cfg = d.groupby(["view", "model"]).median(numeric_only=True).reset_index()
    famcfg = f.groupby(["view", "model"]).median(numeric_only=True).reset_index()
    summary = pd.DataFrame([
        {"quantity": "Threshold-free: pooled AUROC (median over 20 configs)",
         "value": cfg["auroc_pooled"].median()},
        {"quantity": "Threshold-free: median per-family AUROC",
         "value": cfg["auroc_family_median"].median()},
        {"quantity": "Threshold-free: macro per-family AUROC",
         "value": cfg["auroc_family_macro"].median()},
        {"quantity": "Threshold-free: worst per-family AUROC",
         "value": cfg["auroc_family_min"].median()},
        {"quantity": "RANKING gap (per-family minus pooled AUROC)",
         "value": cfg["ranking_gap_family_minus_pooled"].median()},
        {"quantity": "Fixed-threshold: pooled MCC at the deployed threshold",
         "value": cfg["mcc_deployed"].median()},
        {"quantity": "Fixed-threshold: pooled MCC at the oracle pooled threshold",
         "value": cfg["mcc_oracle_pooled"].median()},
        {"quantity": "CALIBRATION gain from moving the single threshold (oracle - deployed)",
         "value": cfg["calibration_gain_mcc"].median()},
        {"quantity": "PER-FAMILY THRESHOLD gain (own threshold - deployed), median over families",
         "value": famcfg["delta_own_minus_deployed"].median()},
    ])
    summary.to_csv(args.out_dir / "t15_summary.csv", index=False)
    logger.info("wrote 3 files to %s", args.out_dir)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
