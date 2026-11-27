"""T27 — family-cluster bootstrap for the holdout metrics and the LOFO-to-holdout gap (Phase 17, review M8).

Why
---
T20's intervals resample the 385 test ransomware rows one by one. Ransomware rows
are clustered by family (15 families of 3-50 rows), so a row-level bootstrap treats
34 BlueSky samples as 34 independent observations. The peer review (Major Comment 8,
"Confidence intervals") asks for intervals whose unit is the held-out family, and
for the headline gap (median LOFO minus holdout MCC over twenty configurations,
0.226) to carry an interval that reflects BOTH family samples: the 25 LOFO families
and the 15 test families. It also asks for balanced accuracy and TPR/FPR pairs.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Inputs, all re-reads (nothing fitted; test-read inventory: re-read class):
  results/m3_predictions.csv  filter = none, 20 view x model cells, all seeds
  results/e3/<view>_none_<model>.csv  M1 (LOFO) fold logs, rows with non-missing MCC
Replicate b (B = 2,000; ``default_rng(20261003 + 2)``):
  test side  draw 15 of the 15 test families with replacement; each ransomware row
             gets weight = number of times its family was drawn; the 133 benign rows
             get multinomial bootstrap weights (benign rows carry no family).
  LOFO side  draw 25 of the 25 training families with replacement; the M1 value of a
             configuration is the median over all fold x seed rows of the drawn
             families (with multiplicity), as in p61_gap_by_metric._load_m1.
  The SAME family draws are used for every configuration, so the across-configuration
  medians are bootstrapped jointly.
Holdout metrics per (configuration, seed) from the frozen y_pred / score with those
weights: MCC, recall, FPR, balanced accuracy, AUROC (weighted Mann-Whitney); seed
median per replicate, as in T20. Point estimates are the unweighted originals and
must reproduce T20 / p61 (asserted to 5e-4).
Reported:
  per configuration  point, family-cluster 95% percentile interval, and T20's
                     row-level interval for comparison;
  across configs     median holdout MCC, median paired gap (MCC and AUROC), and the
                     number of configurations with a positive MCC gap.

Prediction written down before running: cluster intervals are wider than T20's,
most for configurations whose errors concentrate in a few families; the median gap
stays clearly above zero.

Outputs (results/p17/)
  t27_holdout_cluster_ci.csv   view, model, metric, point, ci_lo, ci_hi, t20_lo, t20_hi
  t27_gap_cluster_ci.csv       quantity, point, ci_lo, ci_hi
  t27_gap_draws.csv            replicate-level across-configuration statistics

Run
  .env/bin/python experiments/rq2_family_cluster_bootstrap.py --n-boot 2000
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
from sklearn.metrics import roc_auc_score

from effdim.experiment import ResultsWriter

logger = logging.getLogger(__name__)

SEED = 20261003 + 2
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
MODELS = ["knn", "logreg", "linsvc", "rf", "lightgbm"]
OUT_DIR = Path("results/p17")


def weighted_metrics(pred_rw, pred_bn, wp, wn) -> dict[str, np.ndarray]:
    """MCC / recall / FPR / balanced accuracy for weight matrices wp (B, n1), wn (B, n0)."""
    tp = wp @ pred_rw; fn = wp.sum(1) - tp
    fp = wn @ pred_bn; tn = wn.sum(1) - fp
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
        rec, fpr = tp / (tp + fn), fp / (fp + tn)
    return {"mcc": mcc, "recall": rec, "fpr": fpr, "balanced_accuracy": (rec + 1 - fpr) / 2}


def weighted_auroc(s_rw, s_bn, wp, wn) -> np.ndarray:
    C = (s_rw[:, None] > s_bn[None, :]) + 0.5 * (s_rw[:, None] == s_bn[None, :])
    return ((wp @ C) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def ci(x):
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    B = args.n_boot

    pred = pd.read_csv(args.predictions)
    pred = pred[pred["filter"] == "none"]
    ref = pred[(pred.view == "header") & (pred.model == "logreg")].sort_values("id")
    ids = ref.id.to_numpy()
    y = ref.y_true.to_numpy().astype(int)
    fam = ref.family.to_numpy()
    rw, bn = np.where(y == 1)[0], np.where(y == 0)[0]
    tfams = np.unique(fam[rw])
    assert len(rw) == 385 and len(bn) == 133 and len(tfams) == 15

    rng = np.random.default_rng(SEED)
    # test side: family-cluster weights for ransomware, multinomial for benign
    fam_draw = rng.integers(0, len(tfams), size=(B, len(tfams)))
    fam_count = np.stack([np.bincount(r, minlength=len(tfams)) for r in fam_draw])      # (B, 15)
    fam_pos = np.searchsorted(tfams, fam[rw])
    wp = fam_count[:, fam_pos].astype(float)                                              # (B, 385)
    wn = np.stack([np.bincount(rng.integers(0, len(bn), len(bn)), minlength=len(bn))
                   for _ in range(B)]).astype(float)                                      # (B, 133)

    # LOFO side: family draws shared by every configuration
    m1_logs = {}
    for v in VIEWS:
        for m in MODELS:
            d = pd.read_csv(args.e3_dir / f"{v}_none_{m}.csv")
            m1_logs[(v, m)] = d[d["mcc"].notna()]
    lfams = np.sort(m1_logs[("header", "logreg")].held_family.unique())
    assert len(lfams) == 25
    lofo_draw = rng.integers(0, len(lfams), size=(B, len(lfams)))

    t20 = pd.read_csv("results/p16/t20_m3_bootstrap.csv").set_index(["view", "model", "metric"])
    p61 = pd.read_csv("results/p6/p61_gap_by_metric.csv").set_index(["view", "model"])

    rows = []
    cfg_point, cfg_boot = {}, {}
    for v in VIEWS:
        for m in MODELS:
            cell = pred[(pred.view == v) & (pred.model == m)]
            per_seed_pt = {k: [] for k in ("mcc", "recall", "fpr", "balanced_accuracy", "auroc")}
            per_seed_b = {k: [] for k in per_seed_pt}
            for _, g in cell.groupby("seed"):
                g = g.sort_values("id")
                assert (g.id.to_numpy() == ids).all()
                yp, s = g.y_pred.to_numpy().astype(float), g.score.to_numpy().astype(float)
                one_p, one_n = np.ones((1, len(rw))), np.ones((1, len(bn)))
                pt = weighted_metrics(yp[rw], yp[bn], one_p, one_n)
                for k in pt:
                    per_seed_pt[k].append(float(pt[k][0]))
                per_seed_pt["auroc"].append(float(roc_auc_score(y, s)))
                bt = weighted_metrics(yp[rw], yp[bn], wp, wn)
                for k in bt:
                    per_seed_b[k].append(bt[k])
                per_seed_b["auroc"].append(weighted_auroc(s[rw], s[bn], wp, wn))
            for k in per_seed_pt:
                point = float(np.median(per_seed_pt[k]))
                boot = np.median(np.stack(per_seed_b[k]), axis=0)
                lo, hi = ci(boot)
                key = (v, m, k)
                rows.append({"view": v, "model": m, "metric": k, "point": point, "ci_lo": lo, "ci_hi": hi,
                             "t20_lo": float(t20.loc[key, "ci_lo"]) if key in t20.index else np.nan,
                             "t20_hi": float(t20.loc[key, "ci_hi"]) if key in t20.index else np.nan,
                             "n_seeds": len(per_seed_pt[k]), "n_boot": B})
                if k in ("mcc", "auroc"):
                    cfg_point[(v, m, "m3", k)] = point
                    cfg_boot[(v, m, "m3", k)] = boot
                    if key in t20.index and abs(point - float(t20.loc[key, "point"])) > 5e-4:
                        raise SystemExit(f"{key}: point {point:.4f} != T20 {float(t20.loc[key, 'point']):.4f}")

            # M1 side for this configuration
            d = m1_logs[(v, m)]
            by_fam = {f: d.loc[d.held_family == f, ["mcc", "auroc"]].to_numpy() for f in lfams}
            for j, k in enumerate(("mcc", "auroc")):
                cfg_point[(v, m, "m1", k)] = float(d[k].median())
                if abs(cfg_point[(v, m, "m1", k)] - float(p61.loc[(v, m), f"m1_{k}"])) > 5e-4:
                    raise SystemExit(f"{v}/{m} M1 {k} does not reproduce p61")
                cfg_boot[(v, m, "m1", k)] = np.array(
                    [np.median(np.concatenate([by_fam[lfams[i]][:, j] for i in r])) for r in lofo_draw])
            logger.info("  %-13s %-8s MCC %.3f cluster [%.3f, %.3f] vs row-level [%.3f, %.3f]", v, m,
                        cfg_point[(v, m, "m3", "mcc")], *ci(cfg_boot[(v, m, "m3", "mcc")]),
                        float(t20.loc[(v, m, "mcc"), "ci_lo"]), float(t20.loc[(v, m, "mcc"), "ci_hi"]))

    cfgs = [(v, m) for v in VIEWS for m in MODELS]
    stats, draws = [], {}
    for k in ("mcc", "auroc"):
        gap_pt = np.array([cfg_point[(v, m, "m1", k)] - cfg_point[(v, m, "m3", k)] for v, m in cfgs])
        gap_b = np.stack([cfg_boot[(v, m, "m1", k)] - cfg_boot[(v, m, "m3", k)] for v, m in cfgs])  # (20, B)
        m3_pt = np.array([cfg_point[(v, m, "m3", k)] for v, m in cfgs])
        m3_b = np.stack([cfg_boot[(v, m, "m3", k)] for v, m in cfgs])
        draws[f"median_gap_{k}"] = np.median(gap_b, axis=0)
        draws[f"median_m3_{k}"] = np.median(m3_b, axis=0)
        draws[f"n_positive_gap_{k}"] = (gap_b > 0).sum(0)
        stats += [
            {"quantity": f"median paired LOFO-minus-holdout gap, {k}", "point": float(np.median(gap_pt)),
             **dict(zip(("ci_lo", "ci_hi"), ci(draws[f"median_gap_{k}"])))},
            {"quantity": f"median holdout {k} across configurations", "point": float(np.median(m3_pt)),
             **dict(zip(("ci_lo", "ci_hi"), ci(draws[f"median_m3_{k}"])))},
            {"quantity": f"configurations with positive {k} gap (of 20)", "point": int((gap_pt > 0).sum()),
             **dict(zip(("ci_lo", "ci_hi"), ci(draws[f"n_positive_gap_{k}"])))},
        ]
    if abs(stats[0]["point"] - 0.2262) > 1e-3:
        logger.warning("median MCC gap %.4f differs from the manuscript's 0.226", stats[0]["point"])

    ResultsWriter.write_summary(pd.DataFrame(rows), args.out_dir / "t27_holdout_cluster_ci.csv")
    ResultsWriter.write_summary(pd.DataFrame(stats), args.out_dir / "t27_gap_cluster_ci.csv")
    ResultsWriter.write_summary(pd.DataFrame(draws), args.out_dir / "t27_gap_draws.csv")
    print(pd.DataFrame(stats).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
