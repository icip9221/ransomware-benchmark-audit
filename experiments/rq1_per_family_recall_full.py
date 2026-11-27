"""P6.4 — complete E6: add FPR, Wilson CIs, and the configurations where filters matter.

E6 reported per-family recall for one configuration (header+rf) and nothing else.
Three gaps, all filled here:

  1. FPR on the 133 test goodware, with a Wilson CI. A recall table without a
     false-alarm number says nothing about whether a detector is usable.
  2. Wilson CIs on every per-family recall. Families have 3-50 samples, so the
     intervals are wide and that width is the point — a 100% recall on n=3
     (family 37) is not evidence of anything.
  3. Two configurations where filtering actually changes the answer:
     imported_dll+knn and function_call+knn (P6.3 found kNN is the only model
     that ever benefits from filtering). header+rf was a poor showcase because
     None and MFS are literally identical there.

Everything comes from results/m3_predictions.csv, written by the single primary
M3 run — no model is refitted. Rule 2 of Phase 6 is honoured by recomputing MCC
from those saved predictions and checking it reproduces results/m3_results.csv
to 3 decimals before any of the tables are built.

Outputs: results/p6/p64_per_family_full.csv,
         results/p6/p64_fpr_by_config.csv,
         figures/fig6_per_family_3configs.pdf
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
from sklearn.metrics import matthews_corrcoef

from effdim.experiment import ResultsWriter
from effdim.metrics import wilson_ci
from effdim.plotting import Plotter, filter_label, model_label, view_label

logger = logging.getLogger(__name__)

FAMILY_31 = 31
CONFIGS = [
    # Panel labels are descriptive only; no claim about whether filtering helps is
    # printed on the figure (the direction differs by view, see p64_fpr_by_config.csv).
    ("header", "rf", "highest holdout MCC"),
    ("imported_dll", "knn", "cosine-kNN, sparse view"),
    ("function_call", "knn", "cosine-kNN, sparse view"),
]
FILTERS = ["none", "mfs", "chi2_topk"]
FILTER_COLORS = {"none": "#7f7f7f", "mfs": "#2ca02c", "chi2_topk": "#d62728"}


def verify_against_m3(preds: pd.DataFrame, m3: pd.DataFrame, tol_decimals: int = 3) -> bool:
    """Phase 6 rule 2: predictions must reproduce the committed M3 MCC to 3 decimals."""
    ok = True
    for (view, model, filt), g in preds[preds["seed"] == 0].groupby(["view", "model", "filter"]):
        ref = m3[(m3["view"] == view) & (m3["model"] == model) & (m3["filter"] == filt) & (m3["seed"] == 0)]
        if ref.empty:
            continue
        got = round(float(matthews_corrcoef(g["y_true"], g["y_pred"])), tol_decimals)
        want = round(float(ref["mcc"].iloc[0]), tol_decimals)
        if got != want:
            logger.error("MISMATCH %s/%s/%s: from predictions %.3f vs m3_results %.3f", view, model, filt, got, want)
            ok = False
    return ok


def per_family_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (view, model, _desc) in CONFIGS:
        for filt in FILTERS:
            sub = preds[
                (preds["view"] == view) & (preds["model"] == model)
                & (preds["filter"] == filt) & (preds["seed"] == 0)
            ]
            if sub.empty:
                continue
            rw = sub[sub["y_true"] == 1]
            for family, g in rw.groupby("family"):
                n, k = len(g), int((g["y_pred"] == 1).sum())
                lo, hi = wilson_ci(k, n)
                rows.append(
                    {
                        "view": view, "model": model, "filter": filt, "family": int(family),
                        "n": n, "n_caught": k, "recall": k / n if n else np.nan,
                        "ci_lo": lo, "ci_hi": hi, "ci_width": hi - lo,
                        "is_family_31": int(family) == FAMILY_31,
                    }
                )
    return pd.DataFrame(rows)


def fpr_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (view, model, desc) in CONFIGS:
        for filt in FILTERS:
            sub = preds[
                (preds["view"] == view) & (preds["model"] == model)
                & (preds["filter"] == filt) & (preds["seed"] == 0)
            ]
            if sub.empty:
                continue
            gw = sub[sub["y_true"] == 0]
            rw = sub[sub["y_true"] == 1]
            n_gw, fp = len(gw), int((gw["y_pred"] == 1).sum())
            lo, hi = wilson_ci(fp, n_gw)
            n_rw, tp = len(rw), int((rw["y_pred"] == 1).sum())
            rlo, rhi = wilson_ci(tp, n_rw)
            rows.append(
                {
                    "view": view, "model": model, "filter": filt, "note": desc,
                    "n_goodware": n_gw, "n_false_alarm": fp,
                    "fpr": fp / n_gw, "fpr_ci_lo": lo, "fpr_ci_hi": hi,
                    "n_ransomware": n_rw, "recall_overall": tp / n_rw,
                    "recall_ci_lo": rlo, "recall_ci_hi": rhi,
                    "mcc": float(matthews_corrcoef(sub["y_true"], sub["y_pred"])),
                }
            )
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(5.0 * len(CONFIGS), 7.2), sharey=True)
    for ax, (view, model, desc) in zip(np.atleast_1d(axes), CONFIGS):
        sub = table[(table["view"] == view) & (table["model"] == model)]
        families = sorted(sub["family"].unique())
        ypos = {f: i for i, f in enumerate(families)}
        for offset, filt in enumerate(FILTERS):
            s = sub[sub["filter"] == filt].sort_values("family")
            if s.empty:
                continue
            yy = [ypos[f] + (offset - 1) * 0.22 for f in s["family"]]
            xerr = [
                (s["recall"] - s["ci_lo"]).clip(lower=0).to_numpy(),
                (s["ci_hi"] - s["recall"]).clip(lower=0).to_numpy(),
            ]
            ax.errorbar(s["recall"], yy, xerr=xerr, fmt="o", ms=4, capsize=2,
                        color=FILTER_COLORS[filt], label=filter_label(filt), lw=1.2)
        if FAMILY_31 in ypos:
            # Family 31: all 34 samples have empty import vectors in the released features.
            ax.axhline(ypos[FAMILY_31] + 0.5, color="black", ls="--", lw=0.9)
            ax.axhline(ypos[FAMILY_31] - 0.5, color="black", ls="--", lw=0.9)
        ax.set_yticks(range(len(families)))
        ax.set_yticklabels([f"family {f}" + (" (empty imports)" if f == FAMILY_31 else "") for f in families], fontsize=8)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("Recall on test family (Wilson 95% CI)")
        ax.set_title(f"{view_label(view)} + {model_label(model)}", fontsize=10)
        ax.grid(axis="x", alpha=0.2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="lower left")
    Plotter().save(fig, out_path)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    parser.add_argument("--m3-results", type=Path, default=Path("results/m3_results.csv"))
    parser.add_argument("--plot-only", action="store_true",
                        help="Phase 16 R3: redraw figures/fig6_per_family_3configs from the committed "
                             "results/p6/p64_per_family_full.csv; re-read, nothing fitted")
    args = parser.parse_args(argv)
    if args.plot_only:
        plot(pd.read_csv("results/p6/p64_per_family_full.csv"), Path("figures/fig6_per_family_3configs.pdf"))
        return

    preds = pd.read_csv(args.predictions)
    m3 = pd.read_csv(args.m3_results)

    wanted = preds["view"].isin([v for v, _, _ in CONFIGS]) & preds["filter"].isin(FILTERS)
    if not verify_against_m3(preds[wanted], m3):
        logger.error("Saved predictions do not reproduce results/m3_results.csv — stopping (Phase 6 rule 2).")
        sys.exit(2)
    logger.info("Saved predictions reproduce the committed M3 MCC to 3 decimals.")

    pd.set_option("display.width", 220)
    fam = per_family_table(preds)
    fpr = fpr_table(preds)

    print("\n=== P6.4 overall FPR / recall on M3 (Wilson 95% CI), seed 0 ===")
    print(fpr.round(4).to_string(index=False))

    print("\n=== per-family recall, CI width summary ===")
    print(fam.groupby(["view", "model", "filter"])[["recall", "ci_width"]].median().round(3).to_string())

    print("\n=== family 31 specifically ===")
    print(fam[fam["is_family_31"]].round(3).to_string(index=False))

    print("\n=== widest CIs (smallest families) ===")
    print(fam.nlargest(5, "ci_width")[["view", "model", "filter", "family", "n", "recall", "ci_lo", "ci_hi"]]
          .round(3).to_string(index=False))

    ResultsWriter.write_summary(fam, Path("results/p6/p64_per_family_full.csv"))
    ResultsWriter.write_summary(fpr, Path("results/p6/p64_fpr_by_config.csv"))
    plot(fam, Path("figures/fig6_per_family_3configs.pdf"))


if __name__ == "__main__":
    main()
