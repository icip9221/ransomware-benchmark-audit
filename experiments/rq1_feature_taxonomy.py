"""E1 — Column taxonomy table (RQ1).

For each view: counts and percentages of A/B/C/D columns. Also reports,
per test family, how many class-A (live) columns it "activates" (>=1
nonzero sample) — the family activating the fewest live columns is the
hardest to detect on.

Outputs: results/e1_taxonomy.csv, results/e1_family_activation.csv,
figures/fig1_taxonomy.pdf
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

from effdim.experiment import Experiment, ResultsWriter
from effdim.load import ViewLoader
from effdim.plotting import Plotter
from effdim.taxonomy import ColumnClass, ColumnTaxonomy

logger = logging.getLogger(__name__)


class E1TaxonomyExperiment(Experiment):
    name = "e1_taxonomy"

    @staticmethod
    def _family_activation(view, classes: np.ndarray) -> pd.DataFrame:
        a_mask = classes == ColumnClass.A_LIVE.value
        if not a_mask.any():
            return pd.DataFrame(columns=["view", "family", "n_active_A_cols", "n_A_cols", "n_samples"])
        X_te_a = view.X_te[:, a_mask]
        rows = []
        for fam in sorted(np.unique(view.fam_te).tolist()):
            fam_mask = view.fam_te == fam
            X_fam = X_te_a[fam_mask]
            if hasattr(X_fam, "toarray"):
                active = np.asarray((X_fam != 0).sum(axis=0)).ravel() > 0
            else:
                active = (X_fam != 0).any(axis=0)
            rows.append(
                {
                    "view": view.name,
                    "family": int(fam),
                    "n_active_A_cols": int(active.sum()),
                    "n_A_cols": int(a_mask.sum()),
                    "n_samples": int(fam_mask.sum()),
                }
            )
        return pd.DataFrame(rows)

    def build_arg_parser(self) -> argparse.ArgumentParser:
        parser = super().build_arg_parser()
        parser.add_argument("--plot-only", action="store_true",
                            help="Phase 16 R3: redraw figures/fig1_taxonomy from the committed "
                                 "results/e1_taxonomy.csv; reads no dataset")
        return parser

    def run(self, args: argparse.Namespace) -> None:
        if args.plot_only:
            full_summary = pd.read_csv("results/e1_taxonomy.csv")
            plot_df = full_summary[full_summary["class"] != "total"]
            Plotter().stacked_bar_taxonomy(plot_df, Path("figures/fig1_taxonomy.pdf"))
            return
        loader = ViewLoader()
        taxonomy = ColumnTaxonomy()
        views_to_run = args.views[:2] if args.dry_run else args.views

        summary_frames, activation_frames = [], []
        for name in views_to_run:
            logger.info("E1: taxonomy for view '%s'", name)
            view = loader.load(name)
            classes = taxonomy.classify(view.X_tr, view.X_te)
            summary = ColumnTaxonomy.summary(classes, name)
            summary_frames.append(summary)
            activation_frames.append(self._family_activation(view, classes))

            r = summary.set_index("class")
            logger.info(
                "  %s: total=%d A=%d(%.1f%%) B=%d(%.1f%%) C=%d(%.1f%%) D=%d(%.1f%%)",
                name,
                int(r.loc["total", "n_cols"]),
                int(r.loc["A", "n_cols"]), r.loc["A", "pct"],
                int(r.loc["B", "n_cols"]), r.loc["B", "pct"],
                int(r.loc["C", "n_cols"]), r.loc["C", "pct"],
                int(r.loc["D", "n_cols"]), r.loc["D", "pct"],
            )

        full_summary = pd.concat(summary_frames, ignore_index=True)
        print(full_summary.to_string(index=False))
        ResultsWriter.write_summary(full_summary, Path("results/e1_taxonomy.csv"))

        activation_df = pd.concat(activation_frames, ignore_index=True)
        if not activation_df.empty:
            ResultsWriter.write_summary(activation_df, Path("results/e1_family_activation.csv"))

        plot_df = full_summary[full_summary["class"] != "total"]
        Plotter().stacked_bar_taxonomy(plot_df, Path("figures/fig1_taxonomy.pdf"))


if __name__ == "__main__":
    E1TaxonomyExperiment().main()
