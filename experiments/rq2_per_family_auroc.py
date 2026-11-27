"""T11 — the distribution behind "per-family AUROC = 0.99" (Phase 8; second-audit A5).

The Phase 7 headline reads: per-family AUROC on the holdout is 0.99 against
pooled 0.91, and the Discussion concludes that "novelty itself is solved by these
detectors: every 2022 family is separable from 2022 goodware". The 0.99 is a
**median over 20 (view, model) cells of a median over 15 families** — a median of
medians. This script reports the distribution it summarises, because the
distribution does not support the sentence: a substantial minority of
(configuration, family) cells sit below chance.

Pure re-read: every number comes from the frozen `results/m3_predictions.csv`.
Nothing is fitted and the test set is not re-scored, so this adds no evaluation
to the post-hoc manifest — it only re-reads an existing one (which is itself an
adaptive look; see the test-read inventory in README).

Convention matches t1_lkfo.summarize and the Phase 7 tables: filter 'none',
seed 0, each held-out family scored against the *same* 133 test goodware.

Outputs: results/p8/t11_per_family_auroc.csv      (one row per view x model x family)
         results/p8/t11_per_family_summary.csv    (the distribution + the headline)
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

THRESHOLDS = (0.99, 0.95, 0.90, 0.80, 0.70, 0.50)


def per_family_table(preds_path: Path, filter_name: str = "none", seed: int = 0) -> pd.DataFrame:
    pr = pd.read_csv(preds_path)
    pr = pr[(pr["filter"] == filter_name) & (pr["seed"] == seed)]
    rows = []
    for (view, model), g in pr.groupby(["view", "model"]):
        gw = g[g.y_true == 0]
        pooled = float(roc_auc_score(g.y_true, g.score))
        for family, gf in g[g.y_true == 1].groupby("family"):
            y = np.r_[np.zeros(len(gw)), np.ones(len(gf))]
            s = np.r_[gw.score.to_numpy(), gf.score.to_numpy()]
            rows.append({
                "view": view, "model": model, "family": int(family), "n_rw": int(len(gf)),
                "n_gw": int(len(gw)), "per_family_auroc": float(roc_auc_score(y, s)),
                "pooled_auroc": pooled,
            })
    return pd.DataFrame(rows).sort_values(["view", "model", "family"])


def summarize(tab: pd.DataFrame) -> pd.DataFrame:
    a = tab["per_family_auroc"]
    per_cell_median = tab.groupby(["view", "model"])["per_family_auroc"].median()
    pooled = tab.groupby(["view", "model"])["pooled_auroc"].first()
    rows = [
        {"statistic": "n_cells (view x model x family)", "value": float(len(tab))},
        {"statistic": "headline: median over cells of per-family median",
         "value": float(per_cell_median.median())},
        {"statistic": "median pooled AUROC over cells", "value": float(pooled.median())},
        {"statistic": "pooled-to-per-family gap (median)",
         "value": float(per_cell_median.median() - pooled.median())},
        {"statistic": "per-family AUROC: min", "value": float(a.min())},
        {"statistic": "per-family AUROC: 5th percentile", "value": float(a.quantile(0.05))},
        {"statistic": "per-family AUROC: 25th percentile", "value": float(a.quantile(0.25))},
        {"statistic": "per-family AUROC: median", "value": float(a.median())},
    ]
    for t in THRESHOLDS:
        rows.append({"statistic": f"fraction of cells with AUROC < {t}", "value": float((a < t).mean())})
        rows.append({"statistic": f"count of cells with AUROC < {t}", "value": float((a < t).sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m3-predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--filter", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results/p8"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    tab = per_family_table(a.m3_predictions, a.filter, a.seed)
    summary = summarize(tab)
    out_dir = (a.out_dir / "dryrun") if a.dry_run else a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ResultsWriter.write_summary(tab.round(6), out_dir / "t11_per_family_auroc.csv")
    ResultsWriter.write_summary(summary.round(6), out_dir / "t11_per_family_summary.csv")

    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print("\nworst 12 (configuration, family) cells:")
    print(tab.nsmallest(12, "per_family_auroc").round(3).to_string(index=False))
    print("\nby family, across the 20 configurations:")
    print(tab.groupby("family").agg(n_rw=("n_rw", "first"),
                                    median=("per_family_auroc", "median"),
                                    min=("per_family_auroc", "min"),
                                    max=("per_family_auroc", "max")).round(3).to_string())


if __name__ == "__main__":
    main()
