"""E4/E5 — derived from E3's M1 logs, no new model fitting.

E4 (sensitivity to m): reads the MFS m-sweep files
(``results/e3/<view>_mfs_m*_<model>.csv``, produced by
``pipeline_lofo_m1.py --filters mfs --mfs-m-grid ...``) and summarizes
median/IQR MCC per (view, m), pooled across whatever models were swept.

E5 (filter x model interaction): reads the main comparison grid
(``results/e3/<view>_<filter>_<model>.csv`` for filter in {none, df_topk,
var_topk, chi2_topk, mi_topk, l1_lr, mfs, oracle_a}) and computes, per
(view, filter, model), median MCC, then Delta MCC = filter's median MCC -
'none'’s median MCC.

A failed round has NaN MCC and (once written, then read back) an "error"
column that round-trips as an all-blank-cell CSV column, which pandas
parses as NaN rather than the empty string that was written — so filtering
by `error == ""` silently drops every row. Filtering by `mcc.notna()`
sidesteps this and is simpler: a failed round has NaN mcc by construction.

Outputs: results/e4_sensitivity_m.csv, results/e5_delta_by_model.csv,
figures/fig3_heatmap_delta.pdf, figures/fig4_mcc_vs_m.pdf
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from effdim.experiment import DEFAULT_VIEWS, Experiment, ResultsWriter
from effdim.plotting import Plotter

logger = logging.getLogger(__name__)

_MFS_SWEEP_RE = re.compile(r"^mfs_m(\d+)$")
MAIN_FILTERS = ["none", "df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]


def _read_all(view: str, e3_dir: Path, glob_pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(e3_dir.glob(glob_pattern))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df[df["mcc"].notna()].copy()


def _e4_sensitivity(views: list[str], e3_dir: Path) -> pd.DataFrame:
    rows = []
    for view in views:
        df = _read_all(view, e3_dir, f"{view}_mfs_m*_*.csv")
        if df.empty:
            logger.warning("E4: no MFS m-sweep files found for view '%s' — skipping", view)
            continue
        m_match = df["filter"].str.extract(_MFS_SWEEP_RE)
        df = df[m_match[0].notna()].copy()
        df["m_value"] = m_match[0].dropna().astype(int)
        for m_value, group in df.groupby("m_value"):
            rows.append(
                {
                    "view": view,
                    "m": int(m_value),
                    "median_mcc": float(group["mcc"].median()),
                    "q1_mcc": float(group["mcc"].quantile(0.25)),
                    "q3_mcc": float(group["mcc"].quantile(0.75)),
                    "n_rows": int(len(group)),
                }
            )
    return pd.DataFrame(rows).sort_values(["view", "m"])


def _e5_delta_by_model(views: list[str], e3_dir: Path) -> pd.DataFrame:
    rows = []
    for view in views:
        df = _read_all(view, e3_dir, f"{view}_*.csv")
        if df.empty:
            logger.warning("E5: no comparison-grid files found for view '%s' — skipping", view)
            continue
        df = df[df["filter"].isin(MAIN_FILTERS)]
        median_by = df.groupby(["filter", "model"])["mcc"].median()
        if "none" not in median_by.index.get_level_values("filter"):
            logger.warning("E5: view '%s' has no 'none' baseline rows yet — skipping", view)
            continue
        for (filter_name, model), med in median_by.items():
            none_med = median_by.get(("none", model))
            if none_med is None:
                continue
            rows.append(
                {
                    "view": view,
                    "filter": filter_name,
                    "model": model,
                    "median_mcc": float(med),
                    "median_mcc_none": float(none_med),
                    "delta_mcc": float(med - none_med),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["view", "model", "filter"])


class E4E5FromLogsExperiment(Experiment):
    name = "e4_e5_from_logs"

    def build_arg_parser(self) -> argparse.ArgumentParser:
        parser = super().build_arg_parser()
        parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
        return parser

    def run(self, args: argparse.Namespace) -> None:
        views = args.views if args.views != DEFAULT_VIEWS else DEFAULT_VIEWS
        e3_dir = args.e3_dir

        e4_df = _e4_sensitivity(views, e3_dir)
        if not e4_df.empty:
            print("=== E4: MCC sensitivity to m ===")
            print(e4_df.to_string(index=False))
            ResultsWriter.write_summary(e4_df, Path("results/e4_sensitivity_m.csv"))
            self._plot_mcc_vs_m(e4_df, Path("figures/fig4_mcc_vs_m.pdf"))
        else:
            logger.warning("E4: nothing to summarize (no sweep files found for requested views)")

        e5_df = _e5_delta_by_model(views, e3_dir)
        if not e5_df.empty:
            print("\n=== E5: Delta MCC (filter - none) by model ===")
            print(e5_df.to_string(index=False))
            ResultsWriter.write_summary(e5_df, Path("results/e5_delta_by_model.csv"))
            self._plot_heatmap(e5_df, Path("figures/fig3_heatmap_delta.pdf"))
        else:
            logger.warning("E5: nothing to summarize (no comparison-grid files found for requested views)")

    @staticmethod
    def _plot_mcc_vs_m(e4_df: pd.DataFrame, out_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(7, 5))
        for view, group in e4_df.groupby("view"):
            group = group.sort_values("m")
            ax.plot(group["m"], group["median_mcc"], marker="o", markersize=4, label=view)
            ax.fill_between(group["m"], group["q1_mcc"], group["q3_mcc"], alpha=0.15)
        ax.set_xlabel("m (min family support)")
        ax.set_ylabel("Median MCC (M1, IQR band)")
        ax.set_title("E4 — MCC sensitivity to m")
        ax.legend(frameon=False)
        Plotter().save(fig, out_path)

    @staticmethod
    def _plot_heatmap(e5_df: pd.DataFrame, out_path: Path) -> None:
        views = sorted(e5_df["view"].unique())
        n = len(views)
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.5), squeeze=False)
        axes = axes[0]
        vmax = float(np.nanmax(np.abs(e5_df["delta_mcc"]))) or 1e-6

        for ax, view in zip(axes, views):
            sub = e5_df[e5_df["view"] == view]
            pivot = sub.pivot(index="filter", columns="model", values="delta_mcc")
            pivot = pivot.reindex([f for f in MAIN_FILTERS if f in pivot.index])
            im = ax.imshow(pivot.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index)
            ax.set_title(view)
            for i in range(pivot.shape[0]):
                for j in range(pivot.shape[1]):
                    val = pivot.values[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=axes.tolist(), label="Delta MCC (filter - none)", shrink=0.8)
        fig.suptitle("E5 — Delta MCC (filter - none) by model x view")
        Plotter().save(fig, out_path)


if __name__ == "__main__":
    E4E5FromLogsExperiment().main()
