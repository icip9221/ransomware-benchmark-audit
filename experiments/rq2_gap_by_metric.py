"""P6.1 — Is the M1 -> M3 gap an artifact of MCC's prior dependence?

The headline Phase 5 finding (M1/LOFO median MCC exceeds M3 holdout MCC by
0.25-0.30 for most configurations) is measured with MCC, but the class
balance is inverted between the two protocols:

  M1 test fold : ~227 goodware + ~41 ransomware  (RW ~15%)
  M3 test set  :  133 goodware + 385 ransomware  (RW 74.3%)

MCC and AUPR both depend on the class prior; AUROC does not (it is
rank-based), and TPR@FPR=1% is a within-class rate. So comparing the gap
across all four metrics separates "the model genuinely ranks worse on
unseen families" from "the metric moved because the prior moved".

This script only reads metrics already logged at fold level by
experiments/pipeline_lofo_m1.py (M1) and experiments/pipeline_holdout_m3.py (M3) —
it fits nothing and touches no test data itself. The prior-corrected M1
MCC control column is produced separately by
experiments/rq2_lofo_prior_corrected_mcc.py (which does need per-sample predictions)
and merged in here when available.

Outputs: results/p6/p61_gap_by_metric.csv, figures/fig6_gap_by_metric.pdf
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.models import MODEL_NAMES
from effdim.plotting import Plotter

logger = logging.getLogger(__name__)

METRICS = ["mcc", "auroc", "aupr", "tpr_at_fpr1"]
METRIC_LABELS = {
    "mcc": "MCC (prior-dependent)",
    "auroc": "AUROC (prior-independent)",
    "aupr": "AUPR (prior-dependent)",
    "tpr_at_fpr1": "TPR @ FPR=1% (within-class)",
}


def _load_m1(views: list[str], e3_dir: Path) -> pd.DataFrame:
    """Median per (view, model) over the 125 M1 folds x seeds, filter='none'."""
    rows = []
    for view in views:
        for model in MODEL_NAMES:
            path = e3_dir / f"{view}_none_{model}.csv"
            if not path.exists():
                logger.warning("missing %s — skipping", path)
                continue
            df = pd.read_csv(path)
            df = df[df["mcc"].notna()]
            rec = {"view": view, "model": model, "n_m1_rows": int(len(df))}
            for m in METRICS:
                rec[f"m1_{m}"] = float(df[m].median())
            rows.append(rec)
    return pd.DataFrame(rows)


def _load_m3(views: list[str], m3_path: Path) -> pd.DataFrame:
    df = pd.read_csv(m3_path)
    df = df[(df["filter"] == "none") & (df["view"].isin(views))]
    grouped = df.groupby(["view", "model"])
    rows = []
    for (view, model), g in grouped:
        rec = {"view": view, "model": model, "n_m3_rows": int(len(g))}
        for m in METRICS:
            rec[f"m3_{m}"] = float(g[m].median())
        rows.append(rec)
    return pd.DataFrame(rows)


def build_table(views: list[str], e3_dir: Path, m3_path: Path, prior_path: Path | None) -> pd.DataFrame:
    m1 = _load_m1(views, e3_dir)
    m3 = _load_m3(views, m3_path)
    table = m1.merge(m3, on=["view", "model"], how="inner")
    for m in METRICS:
        table[f"gap_{m}"] = table[f"m1_{m}"] - table[f"m3_{m}"]

    if prior_path is not None and prior_path.exists():
        prior = pd.read_csv(prior_path)
        pr = (
            prior[prior["mcc_prior_corrected"].notna()]
            .groupby(["view", "model"])["mcc_prior_corrected"]
            .median()
            .reset_index()
            .rename(columns={"mcc_prior_corrected": "m1_mcc_prior_corrected"})
        )
        table = table.merge(pr, on=["view", "model"], how="left")
        table["gap_mcc_prior_corrected"] = table["m1_mcc_prior_corrected"] - table["m3_mcc"]
        logger.info("merged prior-corrected M1 MCC from %s", prior_path)
    else:
        logger.warning(
            "no prior-corrected M1 MCC file at %s — run experiments/rq2_lofo_prior_corrected_mcc.py first "
            "to add the control column", prior_path,
        )

    return table.sort_values("gap_mcc", ascending=False).reset_index(drop=True)


def plot(table: pd.DataFrame, out_path: Path) -> None:
    order = table.sort_values("gap_mcc", ascending=False)
    labels = [f"{r.view}\n{r.model}" for r in order.itertuples()]
    x = np.arange(len(order))

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(13, 13), sharex=True)
    for ax, metric in zip(axes, METRICS):
        m1 = order[f"m1_{metric}"].to_numpy()
        m3 = order[f"m3_{metric}"].to_numpy()
        for xi, a, b in zip(x, m1, m3):
            ax.plot([xi, xi], [a, b], color="#bbbbbb", lw=1.4, zorder=1)
        ax.scatter(x, m1, s=34, color="#1f77b4", label="M1 (LOFO median)", zorder=2)
        ax.scatter(x, m3, s=34, color="#d62728", label="M3 (real holdout)", zorder=2)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
        if metric == "mcc":
            ax.legend(frameon=False, fontsize=9, loc="lower left")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=90, fontsize=8)
    axes[0].set_title(
        "P6.1 — M1 (LOFO) vs M3 (holdout) across four metrics, filter='none'\n"
        "ordered by MCC gap; AUROC is prior-independent, MCC/AUPR are not",
        fontsize=11,
    )
    Plotter().save(fig, out_path)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--m3-results", type=Path, default=Path("results/m3_results.csv"))
    parser.add_argument(
        "--prior-mcc", type=Path, default=Path("results/p6/p61_m1_prior_mcc.csv"),
        help="Optional per-fold prior-corrected M1 MCC (from rq2_lofo_prior_corrected_mcc.py)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/p6/p61_gap_by_metric.csv"))
    args = parser.parse_args(argv)

    table = build_table(args.views, args.e3_dir, args.m3_results, args.prior_mcc)

    show = ["view", "model"] + [f"gap_{m}" for m in METRICS]
    if "gap_mcc_prior_corrected" in table.columns:
        show.append("gap_mcc_prior_corrected")
    pd.set_option("display.width", 200)
    print(table[show].round(3).to_string(index=False))

    print("\n--- Gap summary across the 20 (view, model) combinations ---")
    for m in METRICS:
        g = table[f"gap_{m}"]
        print(
            f"{m:12s} median gap={g.median():+.3f}  mean={g.mean():+.3f}  "
            f"#(gap>=0.10)={int((g >= 0.10).sum())}/20  #(gap<0.03)={int((g.abs() < 0.03).sum())}/20"
        )
    if "gap_mcc_prior_corrected" in table.columns:
        g = table["gap_mcc_prior_corrected"].dropna()
        print(
            f"{'mcc_prior':12s} median gap={g.median():+.3f}  mean={g.mean():+.3f}  "
            f"#(gap>=0.10)={int((g >= 0.10).sum())}/{len(g)}"
        )

    ResultsWriter.write_summary(table, args.out)
    plot(table, Path("figures/fig6_gap_by_metric.pdf"))


if __name__ == "__main__":
    main()
