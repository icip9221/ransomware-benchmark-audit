"""E2 — Predicting dead-on-test columns from train-only statistics (RQ2).

For each view: label = 1 if a column is class B (dies on test), 0 if class
A (live), restricted to columns that vary on train (class A or B; C/D are
excluded — matching the study protocol Sec 4.4, "computed only on columns that
vary on train"). Labels come from ColumnTaxonomy, the oracle/diagnostic use
explicitly sanctioned for RQ2. Predictors (DF, DF_RW, DF_GW, FS, FS_0.1,
FS_0.25, chi2, MI, LOFO_dead) come from train data only (train_stats.py,
lofo.py) and never see this label's source (X_test) directly.

Outputs: results/e2_auroc.csv, results/e2_p_dead_given_fs.csv,
results/e2_lofo_calibration.csv, figures/fig2_p_dead_vs_fs.pdf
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
from scipy.stats import spearmanr

from effdim.experiment import Experiment, ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import lofo_dead
from effdim.metrics import auroc_oriented, bootstrap_auroc_ci
from effdim.plotting import Plotter
from effdim.taxonomy import ColumnClass, ColumnTaxonomy
from effdim.train_stats import TrainColumnStatistics

logger = logging.getLogger(__name__)

PREDICTOR_NAMES = ["DF", "DF_RW", "DF_GW", "FS", "FS_0.1", "FS_0.25", "chi2", "MI", "LOFO_dead"]


class E2PredictDeadExperiment(Experiment):
    name = "e2_predict_dead"

    def build_arg_parser(self) -> argparse.ArgumentParser:
        parser = super().build_arg_parser()
        parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for AUROC CI")
        parser.add_argument("--plot-only", action="store_true",
                            help="Phase 16 R3: redraw figures/fig2_p_dead_vs_fs from the committed "
                                 "results/e2_p_dead_given_fs.csv; reads no dataset")
        return parser

    @staticmethod
    def _compute_predictors(view: ViewData, seed: int, n_gw_folds: int) -> dict[str, np.ndarray]:
        stats = TrainColumnStatistics(view.X_tr, view.y_tr, view.fam_tr)
        return {
            "DF": stats.df(),
            "DF_RW": stats.df_rw(),
            "DF_GW": stats.df_gw(),
            "FS": stats.family_support(tau=0.0),
            "FS_0.1": stats.family_support(tau=0.1),
            "FS_0.25": stats.family_support(tau=0.25),
            "chi2": stats.chi2_scores(),
            "MI": stats.mi_scores(seed=seed),
            "LOFO_dead": lofo_dead(view.X_tr, view.y_tr, view.fam_tr, n_gw_folds=n_gw_folds, seed=seed),
        }

    def run(self, args: argparse.Namespace) -> None:
        if args.plot_only:
            Plotter().p_dead_vs_fs_table(pd.read_csv("results/e2_p_dead_given_fs.csv"), Path("figures/fig2_p_dead_vs_fs.pdf"))
            return
        loader = ViewLoader()
        taxonomy = ColumnTaxonomy()
        views_to_run = args.views[:2] if args.dry_run else args.views
        n_boot = 50 if args.dry_run else args.n_boot
        n_gw_folds = 2 if args.dry_run else 5

        auroc_rows, p_dead_rows, calibration_rows = [], [], []
        fig_data = {}

        for name in views_to_run:
            logger.info("E2: predicting dead columns for view '%s'", name)
            view = loader.load(name)
            classes = taxonomy.classify(view.X_tr, view.X_te)

            train_varying = (classes == ColumnClass.A_LIVE.value) | (classes == ColumnClass.B_DEAD_TEST.value)
            dead_label_full = (classes == ColumnClass.B_DEAD_TEST.value).astype(int)
            y = dead_label_full[train_varying]

            preds = self._compute_predictors(view, seed=0, n_gw_folds=n_gw_folds)

            for pred_name in PREDICTOR_NAMES:
                scores = preds[pred_name][train_varying]
                auc, orientation = auroc_oriented(y, scores)
                lo, hi = bootstrap_auroc_ci(y, scores, orientation, n_boot=n_boot, seed=0)
                auroc_rows.append(
                    {
                        "view": name,
                        "predictor": pred_name,
                        "auroc": auc,
                        "orientation": orientation,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "n_cols": int(train_varying.sum()),
                    }
                )
                logger.info("  %-9s AUROC=%.3f [%.3f, %.3f] (orient=%+d)", pred_name, auc, lo, hi, orientation)

            fs = preds["FS"][train_varying]
            for k in range(0, 26):
                k_mask = fs == k
                n_k = int(k_mask.sum())
                if n_k == 0:
                    continue
                p_dead_rows.append({"view": name, "fs": k, "n_cols": n_k, "p_dead": float(y[k_mask].mean())})
            fig_data[name] = (fs, y)

            lofo_pred = preds["LOFO_dead"][train_varying]
            rho, pval = spearmanr(lofo_pred, y)
            logger.info("  LOFO_dead Spearman rho=%.3f (p=%.2e) vs actual dead-on-test", rho, pval)

            bin_edges = np.linspace(0, 1, 11)
            bin_idx = np.clip(np.digitize(lofo_pred, bin_edges[1:-1]), 0, 9)
            for b in range(10):
                b_mask = bin_idx == b
                if b_mask.sum() == 0:
                    continue
                calibration_rows.append(
                    {
                        "view": name,
                        "bin_lo": bin_edges[b],
                        "bin_hi": bin_edges[b + 1],
                        "n_cols": int(b_mask.sum()),
                        "mean_predicted": float(lofo_pred[b_mask].mean()),
                        "actual_dead_rate": float(y[b_mask].mean()),
                        "spearman_rho": rho,
                        "spearman_p": pval,
                    }
                )

        auroc_df = pd.DataFrame(auroc_rows)
        print(auroc_df.to_string(index=False))
        ResultsWriter.write_summary(auroc_df, Path("results/e2_auroc.csv"))
        ResultsWriter.write_summary(pd.DataFrame(p_dead_rows), Path("results/e2_p_dead_given_fs.csv"))
        ResultsWriter.write_summary(pd.DataFrame(calibration_rows), Path("results/e2_lofo_calibration.csv"))

        Plotter().p_dead_vs_fs(fig_data, Path("figures/fig2_p_dead_vs_fs.pdf"))


if __name__ == "__main__":
    E2PredictDeadExperiment().main()
