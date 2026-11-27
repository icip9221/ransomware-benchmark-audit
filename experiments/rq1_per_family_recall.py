"""E6 — Per-family recall on M3 (RQ3 follow-up), None vs MFS, with Wilson CI.

Must run AFTER pipeline_holdout_m3.py. "Best configuration" (Sec 4.4/4.5) is
resolved here as: the single (view, model) pair with the highest mean M3
MCC under filter='mfs' across seeds (Oracle-A excluded — it's a
diagnostic ceiling, never a fair baseline). Recall for randomized models
(rf, lightgbm) uses seed=0's predictions specifically — a documented
simplification rather than pooling/voting across all 10 seeds, to keep
the per-family table a single, readable comparison.

Family 31 (test) is reported inline like every other family AND singled
out separately, per the exploratory data analysis: its imported_dll/
function_call vectors are 100% empty due to an extraction failure, not a
generalization failure, so a near-zero recall there for those two views
reflects the tool, not the model.

Outputs: results/e6_per_family.csv, figures/fig5_per_family.pdf
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from effdim.experiment import ResultsWriter
from effdim.metrics import wilson_ci
from effdim.models import MODEL_NAMES
from effdim.plotting import Plotter

logger = logging.getLogger(__name__)

FAMILY_31 = 31


def _pick_best_config(m3_results: pd.DataFrame) -> tuple[str, str]:
    mfs = m3_results[(m3_results["filter"] == "mfs") & (m3_results["model"].isin(MODEL_NAMES))]
    by_view_model = mfs.groupby(["view", "model"])["mcc"].mean().sort_values(ascending=False)
    best_view, best_model = by_view_model.index[0]
    logger.info(
        "Best config: view=%s model=%s (mean M3 MCC under mfs = %.4f)",
        best_view, best_model, by_view_model.iloc[0],
    )
    return best_view, best_model


def _per_family_table(preds: pd.DataFrame, view: str, model: str, filter_name: str) -> pd.DataFrame:
    sub = preds[
        (preds["view"] == view) & (preds["model"] == model) & (preds["filter"] == filter_name)
        & (preds["seed"] == 0) & (preds["y_true"] == 1)
    ]
    rows = []
    for family, group in sub.groupby("family"):
        n = len(group)
        k = int((group["y_pred"] == 1).sum())
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                "family": int(family), "filter": filter_name, "n": n, "n_caught": k,
                "recall": k / n if n else float("nan"), "ci_lo": lo, "ci_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def run(m3_results_path: Path, m3_predictions_path: Path) -> None:
    m3_results = pd.read_csv(m3_results_path)
    preds = pd.read_csv(m3_predictions_path)

    best_view, best_model = _pick_best_config(m3_results)

    none_table = _per_family_table(preds, best_view, best_model, "none")
    mfs_table = _per_family_table(preds, best_view, best_model, "mfs")
    table = pd.merge(
        none_table, mfs_table, on="family", suffixes=("_none", "_mfs")
    ).sort_values("family")
    table["view"] = best_view
    table["model"] = best_model
    table["is_family_31"] = table["family"] == FAMILY_31

    print(table.to_string(index=False))
    ResultsWriter.write_summary(table, Path("results/e6_per_family.csv"))

    fam31_row = table[table["family"] == FAMILY_31]
    if not fam31_row.empty:
        r = fam31_row.iloc[0]
        logger.info(
            "Family 31 (known extraction-failure case, see the exploratory data analysis): "
            "recall none=%.2f mfs=%.2f (n=%d)", r["recall_none"], r["recall_mfs"], r["n_none"],
        )

    _plot(table, best_view, best_model, Path("figures/fig5_per_family.pdf"))


def _plot(table: pd.DataFrame, view: str, model: str, out_path: Path) -> None:
    table = table.sort_values("family")
    families = table["family"].tolist()
    y = list(range(len(families)))

    fig, ax = plt.subplots(figsize=(7, 0.4 * len(families) + 2))
    for offset, (suffix, color, label) in enumerate(
        [("_none", "#7f7f7f", "None"), ("_mfs", "#2ca02c", "MFS")]
    ):
        yy = [v + (offset - 0.5) * 0.18 for v in y]
        recall = table[f"recall{suffix}"]
        lo = table[f"ci_lo{suffix}"]
        hi = table[f"ci_hi{suffix}"]
        xerr = [(recall - lo).clip(lower=0), (hi - recall).clip(lower=0)]
        ax.errorbar(recall, yy, xerr=xerr, fmt="o", color=color, label=label, markersize=5, capsize=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"family {f}" + (" *" if f == FAMILY_31 else "") for f in families])
    ax.set_xlabel("Recall (TPR) on test family, Wilson 95% CI")
    ax.set_xlim(-0.02, 1.02)
    ax.set_title(f"E6 — Per-family recall, None vs MFS\n(view={view}, model={model}; * = family 31, known extraction failure)")
    ax.legend(frameon=False)
    Plotter().save(fig, out_path)


class E6PerFamilyExperiment:
    name = "e6_per_family"

    def main(self, argv: list[str] | None = None) -> None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--m3-results", type=Path, default=Path("results/m3_results.csv"))
        parser.add_argument("--m3-predictions", type=Path, default=Path("results/m3_predictions.csv"))
        args = parser.parse_args(argv)
        if not args.m3_results.exists() or not args.m3_predictions.exists():
            logger.error("Missing M3 outputs — run pipeline_holdout_m3.py --i-am-sure first.")
            sys.exit(1)
        run(args.m3_results, args.m3_predictions)


if __name__ == "__main__":
    E6PerFamilyExperiment().main()
