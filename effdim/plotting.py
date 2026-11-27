"""Shared plotting utilities: consistent style, dual PDF+PNG export.

A small ``Plotter`` facade centralizes the figure-export convention (both
formats, print-legible font sizes) so individual experiment scripts only
need to build the data and call one method.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TAXONOMY_COLORS = {
    "A": "#2ca02c",  # live — green
    "B": "#d62728",  # dead on test — red
    "C": "#ff7f0e",  # OOV — orange
    "D": "#7f7f7f",  # dead both — grey
}
TAXONOMY_LABELS = {
    "A": "A — live (train & test)",
    "B": "B — dead on test",
    "C": "C — OOV (train only const.)",
    "D": "D — dead both",
}

# Manuscript names for code identifiers (Phase 16 R3). Every figure must use these;
# no panel may print a repository identifier such as ``imported_dll`` or ``linsvc``.
VIEW_LABELS = {
    "header": "Header",
    "entropy": "Section entropy",
    "imported_dll": "DLL imports",
    "function_call": "API functions",
    "combined4": "Combined",
}
MODEL_LABELS = {
    "knn": "Cosine-kNN",
    "logreg": "Logistic regression",
    "linsvc": "Linear SVM",
    "rf": "Random forest",
    "lightgbm": "LightGBM",
}
FILTER_LABELS = {
    "none": "no selection",
    "mfs": "MFS",
    "chi2_topk": "chi-squared top-k",
    "df_topk": "DF top-k",
    "var_topk": "variance top-k",
    "mi_topk": "MI top-k",
    "l1_lr": "L1 logistic",
    "oracle_a": "Oracle-A",
}


def view_label(name: str) -> str:
    return VIEW_LABELS.get(name, name)


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def filter_label(name: str) -> str:
    return FILTER_LABELS.get(name, name)


class Plotter:
    """Facade for figure styling and dual-format (PDF+PNG) export."""

    def __init__(self, font_size: int = 11) -> None:
        self.font_size = font_size
        plt.rcParams.update({"font.size": font_size})

    def save(self, fig: plt.Figure, out_path: Path) -> None:
        """Save ``fig`` as both PDF and PNG next to ``out_path`` (extension ignored)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stem = out_path.with_suffix("")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
        plt.close(fig)
        logger.info("Saved figure to %s.{pdf,png}", stem)

    def stacked_bar_taxonomy(self, summary: pd.DataFrame, out_path: Path) -> None:
        """Stacked bar of % columns per class (A/B/C/D), one bar per view.

        ``summary`` must have columns view/class/pct (as produced by
        :meth:`effdim.taxonomy.ColumnTaxonomy.summary`, excluding the
        'total' rows).
        """
        views = summary["view"].unique().tolist()
        classes = [c for c in ["A", "B", "C", "D"] if c in summary["class"].unique()]

        fig, ax = plt.subplots(figsize=(1.6 * len(views) + 2, 5))
        bottom = np.zeros(len(views))
        for cls in classes:
            pcts = []
            for view in views:
                row = summary[(summary["view"] == view) & (summary["class"] == cls)]
                pcts.append(float(row["pct"].iloc[0]) if len(row) else 0.0)
            pcts = np.array(pcts)
            ax.bar([view_label(v) for v in views], pcts, bottom=bottom, label=TAXONOMY_LABELS[cls], color=TAXONOMY_COLORS[cls])
            bottom += pcts

        ax.set_ylabel("% of columns")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
        self.save(fig, out_path)

    def p_dead_vs_fs(self, fig_data: dict, out_path: Path) -> None:
        """Line plot of P(dead on test | FS = k), k=1..25, one line per view.

        ``fig_data`` maps view name -> (fs_values, dead_labels) arrays,
        both restricted to train-varying columns (classes A/B).
        """
        fig, ax = plt.subplots(figsize=(7, 5))
        for view_name, (fs, dead) in fig_data.items():
            ks, p_dead, n = [], [], []
            for k in range(1, 26):
                mask = fs == k
                if mask.sum() == 0:
                    continue
                ks.append(k)
                p_dead.append(dead[mask].mean())
                n.append(int(mask.sum()))
            ax.plot(ks, p_dead, marker="o", markersize=3, label=view_label(view_name))

        ax.set_xlabel("Family support (FS): training ransomware families containing the column")
        ax.set_ylabel("P(dead on test)")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False)
        self.save(fig, out_path)

    def p_dead_vs_fs_table(self, table: pd.DataFrame, out_path: Path) -> None:
        """Same figure as :meth:`p_dead_vs_fs` but drawn from the committed
        ``results/e2_p_dead_given_fs.csv`` (columns view/fs/n_cols/p_dead) — a pure
        re-read that needs no data access (Phase 16 R3 figure regeneration)."""
        fig, ax = plt.subplots(figsize=(7, 5))
        for view_name in table["view"].unique():
            sub = table[(table["view"] == view_name) & (table["fs"].between(1, 25))].sort_values("fs")
            ax.plot(sub["fs"], sub["p_dead"], marker="o", markersize=3, label=view_label(view_name))
        ax.set_xlabel("Family support (FS): training ransomware families containing the column")
        ax.set_ylabel("P(dead on test)")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False)
        self.save(fig, out_path)
