"""P71 — every manuscript figure redrawn in one consistent style, plus two new figures (Phase 17).

Why
---
The paper's figures came from nine scripts written over sixteen phases: fonts, sizes and
colours differ between them, the same model changes colour from panel to panel (BODMAS
2x2), labels collide with bars (batch figure), and the selector heatmap still showed the
legacy scaler-first pipeline after Table 2 moved to the selector-first one. This script
redraws all of them from the stored result CSVs in one style and adds two figures for
Phase 17 results (the crossed BODMAS design and the null controls).

Rules (dataviz method; palette validated with validate_palette.js, 5 slots light: ALL PASS)
  * one categorical palette in fixed order; a model keeps its colour AND marker in every
    figure (RF blue o, LightGBM orange s, logistic regression aqua ^, linear SVM yellow D,
    cosine-kNN magenta v), so identity never rests on colour alone;
  * diverging blue <-> red with a neutral grey midpoint for signed differences;
  * thin marks, solid hairline grid, recessive axes, ink-coloured text, a legend for every
    multi-series panel, selective direct labels only;
  * vector PDF with embedded TrueType fonts (fonttype 42) plus a PNG preview.

Pure re-read: every value comes from files under results/; nothing is fitted and no test
data is read beyond what those files already contain. Outputs go to figures/v2/ under the
same file names the manuscript uses (the old figures in figures/ are left untouched).

Run
  .env/bin/python experiments/report_figures.py            # all figures
  .env/bin/python experiments/report_figures.py --only fig5_batch_separability
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)
OUT = Path("figures/v2")

# ----------------------------------------------------------------------------- style
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # validated categorical slots 1-5
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL, NEUTRAL_LIGHT = "#e1e0d9", "#c3c2b7", "#a9a79f", "#e6e5e0"
MODELS = ["rf", "lightgbm", "logreg", "linsvc", "knn"]
MODEL_LABEL = {"rf": "Random forest", "lightgbm": "LightGBM", "logreg": "Logistic regression",
               "linsvc": "Linear SVM", "knn": "Cosine-kNN"}
MODEL_COLOR = dict(zip(MODELS, S))
MODEL_MARKER = {"rf": "o", "lightgbm": "s", "logreg": "^", "linsvc": "D", "knn": "v"}
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
VIEW_LABEL = {"header": "Header", "entropy": "Section entropy", "imported_dll": "DLL imports",
              "function_call": "API functions", "combined4": "Combined", "3gram": "Opcode 3-gram",
              "4gram": "Opcode 4-gram", "5gram": "Opcode 5-gram"}
FILTER_LABEL = {"df_topk": "DF top-k", "var_topk": "Variance top-k", "chi2_topk": "χ² top-k",
                "mi_topk": "MI top-k", "l1_lr": "L1 logistic", "mfs": "MFS", "oracle_a": "Oracle-A", "none": "No selection"}
SPLITS = ["S0_closed", "S2_family_only", "S3_time_only", "S1_family_time"]
# Scenario names in the paper are B0-B3 (BODMAS), so they do not collide with Supplementary Sections S1-S14;
# the result files keep their original split keys (S0_closed, ...).
SPLIT_LABEL = {"S0_closed": "B0\nclosed", "S2_family_only": "B2\nnew families,\nsame window",
               "S3_time_only": "B3\nsame families,\nlater window", "S1_family_time": "B1\nnew families,\nlater window"}
W2, W1 = 7.0, 3.4          # two-column and one-column widths, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 6,
    "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220, "figure.dpi": 110,
    "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
})
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#8f2020", "#e34948", "#f3c9c4", "#f0efec", "#c4dbf5", "#2a78d6", "#0d366b"])


# Phase 17: file names describe the content (review minor 18), not the analysis history.
FILE_NAME = {'fig7_heatmap_two_levels': 'fig_selector_heatmap', 'fig7_lkfo_curve': 'fig_lkfo_curve', 'fig18_null_controls': 'fig_null_controls', 'fig5_batch_separability': 'fig_batch_separability', 'fig16_bodmas_2x2': 'fig_bodmas_scenarios', 'fig17_bodmas_crossed': 'fig_bodmas_crossed', 'fig1_taxonomy': 'fig_taxonomy', 'fig2_p_dead_vs_fs': 'fig_dead_vs_support', 'figS1_family23': 'fig_thanos_mfs', 'fig6_per_family_3configs': 'fig_per_family_recall', 'figS2_wave_transfer': 'fig_wave_transfer', 'fig16_bodmas_per_family': 'fig_bodmas_per_family', 'fig16_bodmas_blocks': 'fig_bodmas_blocks'}


def save(fig, name: str) -> None:
    name = FILE_NAME.get(name, name)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.03, dpi=200)
    plt.close(fig)
    logger.info("wrote %s/%s.{pdf,png}", OUT, name)


def model_handles(models=MODELS, lw=1.5):
    return [Line2D([], [], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], lw=lw, ms=5, label=MODEL_LABEL[m])
            for m in models]


# ----------------------------------------------------------------------------- figures
def fig1_taxonomy():
    tax = pd.read_csv("results/e1_taxonomy.csv")
    tax = tax[tax["class"] != "total"]
    null = pd.read_csv("results/p17/t25_dead_null_summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    cls_color = {"A": S[0], "B": S[1], "C": S[3], "D": NEUTRAL}
    cls_label = {"A": "A: varies on both", "B": "B: varies in training only (dead on test)", "C": "C: varies on test only", "D": "D: constant on both"}
    y = np.arange(len(VIEWS))[::-1]
    left = np.zeros(len(VIEWS))
    for c in "ABCD":
        vals = np.array([float(tax[(tax.view == v) & (tax["class"] == c)].pct.iloc[0]) for v in VIEWS])
        a.barh(y, vals, left=left, color=cls_color[c], height=0.62, edgecolor="white", linewidth=1.2, label=cls_label[c])
        for yi, l, v in zip(y, left, vals):
            if v >= 9:
                a.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7,
                       color="white" if c in "AB" else INK)
        left += vals
    a.set_yticks(y, [VIEW_LABEL[v] for v in VIEWS])
    a.set_xlim(0, 100); a.set_xlabel("Share of columns (%)"); a.grid(axis="y", visible=False)
    a.set_title("(a) Column taxonomy, training vs test partition")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, handlelength=1.2)
    for yi, v in zip(y, VIEWS):
        fam = null[(null.view == v) & (null.null == "family")].iloc[0]
        iid = null[(null.view == v) & (null.null == "iid")].iloc[0]
        b.plot([fam.null_lo_pct, fam.null_hi_pct], [yi, yi], color=NEUTRAL, lw=4, solid_capstyle="round", zorder=2)
        b.plot(fam.null_mean_pct, yi, "o", color="white", mec=INK2, ms=5, zorder=3)
        b.plot(iid.null_mean_pct, yi, "|", color=INK2, ms=9, mew=1.2, zorder=3)
        b.plot(fam.observed_pct, yi, "o", color=S[1], ms=6.5, zorder=4)
    b.set_yticks(y, [VIEW_LABEL[v] for v in VIEWS]); b.set_xlim(0, 100)
    b.set_xlabel("Dead-on-test columns (%)"); b.grid(axis="y", visible=False)
    b.set_title("(b) Observed vs 518-file null")
    b.legend(handles=[Line2D([], [], marker="o", color=S[1], ls="", ms=6.5, label="observed (test)"),
                      Line2D([], [], marker="o", color="white", mec=INK2, ls="", ms=5, label="family null mean"),
                      Patch(color=NEUTRAL, label="family null 95% range"),
                      Line2D([], [], marker="|", color=INK2, ls="", ms=9, mew=1.2, label="random-file null mean")],
             loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, handlelength=1.2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1_taxonomy")


def fig2_p_dead_vs_fs():
    d = pd.read_csv("results/e2_p_dead_given_fs.csv")
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 2.7))
    for i, v in enumerate(VIEWS):
        g = d[d.view == v].sort_values("fs")
        ax.plot(g.fs, g.p_dead, color=S[i], marker="osD^"[i], ms=4, lw=1.4, label=VIEW_LABEL[v])
    ax.set_xlabel("Training families in which the column occurs (family support)")
    ax.set_ylabel("P(dead on test)"); ax.set_ylim(-0.03, 1.03); ax.set_xlim(0.5, 25.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "fig2_p_dead_vs_fs")


def fig5_batch_separability():
    nulls = pd.concat([pd.read_csv(f"results/p16/t21_batch_null_2000_{t}.csv") for t in ("a", "b")])
    ci = pd.read_csv("results/p16/t20_batch_bootstrap.csv")
    rows = []
    for _, r in nulls.iterrows():
        c = ci[(ci.view == r["view"]) & (ci.classifier == r["classifier"])].iloc[0]
        rows.append({"view": r["view"], "clf": r["classifier"], "auc": r.observed_auroc, "lo": c.ci_lo, "hi": c.ci_hi, "nmax": r.null_max})
    oc = pd.read_csv("results/p16/t20_opcode_bootstrap.csv")
    for v in ("3gram", "4gram", "5gram"):
        t = pd.read_csv(f"results/p16/t23_ngram_batch_{v}.csv")
        for _, r in t.iterrows():
            c = oc[(oc.view == v) & (oc.classifier == r.classifier)].iloc[0]
            rows.append({"view": v, "clf": r.classifier, "auc": r.observed_auroc, "lo": c.ci_lo, "hi": c.ci_hi, "nmax": r.null_max})
    d = pd.DataFrame(rows)
    order = VIEWS + ["3gram", "4gram", "5gram"]
    uni = pd.read_csv("results/p7/t5_batch_univariate.csv").sort_values("univariate_auroc")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(order))[::-1]
    nmax = d.groupby("view").nmax.max().reindex(order).to_numpy()
    a.barh(y, nmax - 0.5, left=0.5, height=0.7, color=NEUTRAL_LIGHT, zorder=1)
    for off, clf in ((0.15, "rf"), (-0.15, "logreg")):
        g = d[d.clf == clf].set_index("view").reindex(order)
        a.errorbar(g.auc, y + off, xerr=[g.auc - g.lo, g.hi - g.auc], fmt=MODEL_MARKER[clf], color=MODEL_COLOR[clf],
                   ms=5, elinewidth=1.1, capsize=0, zorder=3, label=MODEL_LABEL[clf])
    a.axvline(0.5, color=AXIS, lw=0.9, zorder=2)
    a.axhline(y[3] - 0.5, color=AXIS, lw=0.8)
    a.set_yticks(y, [VIEW_LABEL[v] for v in order]); a.grid(axis="y", visible=False)
    a.set_xlim(0.45, 1.0); a.set_xlabel("Batch AUROC, benign files only (95% bootstrap interval)")
    a.set_title("(a) Benign-only classifier, 5-fold CV")
    handles = a.get_legend_handles_labels()[0] + [Patch(color=NEUTRAL_LIGHT, label="permutation null, up to its maximum")]
    a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.18), ncol=2, handlelength=1.4)
    yb = np.arange(len(uni))
    b.barh(yb, uni.univariate_auroc - 0.5, left=0.5, color=S[0], height=0.58, edgecolor="white", linewidth=1)
    for yi, r in zip(yb, uni.itertuples()):
        b.text(r.univariate_auroc + 0.006, yi, f"{r.univariate_auroc:.2f}", va="center", fontsize=7, color=INK2)
    b.set_yticks(yb, [f"{r.column}\n{VIEW_LABEL[r.view]}" for r in uni.itertuples()], fontsize=7)
    b.set_xlim(0.5, 1.0); b.set_xlabel("Single-feature batch AUROC"); b.grid(axis="y", visible=False)
    b.set_title("(b) Strongest single features")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_batch_separability")


def fig7_heatmap_two_levels():
    sf = pd.read_csv("results/p17/t30_m1_two_levels.csv")
    c4 = pd.read_csv("results/p7/t3_stats_two_levels.csv")
    c4 = c4[c4.view == "combined4"]
    d = pd.concat([sf, c4], ignore_index=True)
    filters = ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]
    cols = [(v, f) for v in VIEWS for f in filters] + [("combined4", f) for f in ["mfs", "chi2_topk", "l1_lr", "oracle_a"]]
    models = ["logreg", "linsvc", "knn", "rf", "lightgbm"]
    norm = SymLogNorm(linthresh=0.01, linscale=1.0, vmin=-0.12, vmax=0.12, base=10)
    fig, axes = plt.subplots(2, 1, figsize=(W2, 4.3), sharex=True)
    for ax, level, title in zip(axes, ("fold", "family"), ("(a) Fold level, n = 125 folds", "(b) Family level, n = 25 families")):
        M = np.full((len(models), len(cols)), np.nan); sig = np.zeros_like(M, dtype=bool)
        idx = d.set_index(["view", "filter", "model"])
        for j, (v, f) in enumerate(cols):
            for i, m in enumerate(models):
                if (v, f, m) in idx.index:
                    r = idx.loc[(v, f, m)]
                    M[i, j] = r[f"{level}_mean_paired_diff"]; sig[i, j] = bool(r[f"{level}_sig"])
        im = ax.imshow(M, cmap=DIVERGING, norm=norm, aspect="auto", interpolation="nearest")
        ii, jj = np.where(sig)
        ax.scatter(jj, ii, s=9, c=INK, edgecolors="white", linewidths=0.6, zorder=3)
        ax.set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
        ax.grid(False)
        for k in (7, 14, 21, 28):
            ax.axvline(k - 0.5, color="white", lw=2.2)
        ax.set_xticks(np.arange(len(cols)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(models)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="minor", length=0)
        ax.set_title(title)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    axes[1].set_xticks(range(len(cols)), [FILTER_LABEL[f] for _, f in cols], rotation=90, fontsize=7)
    for ax in axes:
        for k, v in enumerate(VIEWS + ["combined4"]):
            centre = k * 7 + 3 if v != "combined4" else 28 + 1.5
            ax.text(centre, -0.62, VIEW_LABEL[v], ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_title(ax.get_title(loc="left"), loc="left", pad=13)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, ticks=[-0.1, -0.05, -0.02, -0.01, 0, 0.01, 0.02, 0.05, 0.1])
    cb.ax.set_yticklabels(["−0.10", "−0.05", "−0.02", "−0.01", "0", "+0.01", "+0.02", "+0.05", "+0.10"], fontsize=7)
    cb.set_label("Mean paired Δ MCC, selector − no selection", fontsize=7.5); cb.outline.set_visible(False)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, mec="white", ms=4, label="Holm-corrected p < 0.05"),
                        Patch(color=S[0], label="selector helps"), Patch(color="#e34948", label="selector harms")],
               loc="upper center", bbox_to_anchor=(0.45, -0.075), ncol=3)
    save(fig, "fig7_heatmap_two_levels")


def fig7_lkfo_curve():
    d = pd.read_csv("results/p7/t1_lkfo_summary.csv")
    ks = [1, 5, 10, 15]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.55), sharey=True)
    for ax, v in zip(axes, VIEWS):
        for m in MODELS:
            r = d[(d.view == v) & (d.model == m)].iloc[0]
            ys = [r[f"mcc_k{k}"] for k in ks]
            ax.plot(ks, ys, color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ms=3.8, lw=1.3)
            ax.plot([19.5], [r.m3_mcc], marker=MODEL_MARKER[m], color="white", mec=MODEL_COLOR[m], mew=1.4, ms=5.5, ls="")
        ax.axvline(17.5, color=AXIS, lw=0.8)
        ax.set_xticks(ks + [19.5], ["1", "5", "10", "15", "holdout"])
        ax.set_xlim(0, 21.5); ax.set_title(VIEW_LABEL[v])
        ax.set_xlabel("held-out training families k")
    axes[0].set_ylabel("Median MCC (no selection)")
    fig.legend(handles=model_handles() + [Line2D([], [], marker="o", color="white", mec=INK2, mew=1.4, ls="",
                                                 label="official holdout (hollow)")],
               loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=6, handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig7_lkfo_curve")


def figS1_family23():
    f = pd.read_csv("results/p7/t3_family23_mcc_by_family.csv").sort_values("held_family")
    fig, ax = plt.subplots(figsize=(W2, 2.3))
    col = [S[1] if h == 23 else NEUTRAL for h in f.held_family]
    ax.bar(f.held_family, f["diff"], color=col, width=0.72, edgecolor="white", linewidth=1)
    ax.axhline(0, color=INK2, lw=0.8)
    t = f[f.held_family == 23].iloc[0]
    ax.annotate(f"Thanos (23): {t.none:.3f} → {t.mfs:.3f}", xy=(23, t["diff"]), xytext=(19.2, t["diff"] * 0.86),
                ha="right", va="center", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    others = f[f.held_family != 23]["diff"]
    ax.text(0.6, max(0.08, t["diff"] * 0.25), f"other 24 families: median {others.median():+.3f} (range {others.min():+.3f} to {others.max():+.3f})",
            fontsize=7.5, color=INK2)
    ax.set_xticks(f.held_family); ax.set_xlabel("Held-out training family (ID)")
    ax.set_ylabel("Δ MCC, MFS − no selection"); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "figS1_family23")


def fig6_per_family_3configs():
    d = pd.read_csv("results/p6/p64_per_family_full.csv")
    configs = d[["view", "model"]].drop_duplicates().itertuples(index=False)
    configs = [c for c in configs]
    filters = [("none", S[0], "o"), ("mfs", S[1], "s"), ("chi2_topk", S[2], "^")]
    fams = sorted(d.family.unique())
    fig, axes = plt.subplots(1, len(configs), figsize=(W2, 3.9), sharey=True)
    for ax, (v, m) in zip(np.atleast_1d(axes), configs):
        y = {f: i for i, f in enumerate(fams[::-1])}
        if 31 in y:
            ax.axhspan(y[31] - 0.5, y[31] + 0.5, color=NEUTRAL_LIGHT, zorder=0)
        for k, (flt, c, mk) in enumerate(filters):
            g = d[(d.view == v) & (d.model == m) & (d["filter"] == flt)]
            yy = np.array([y[f] for f in g.family]) + (1 - k) * 0.24
            ax.errorbar(g.recall, yy, xerr=[(g.recall - g.ci_lo).clip(lower=0), (g.ci_hi - g.recall).clip(lower=0)],
                        fmt=mk, color=c, ms=3.8, elinewidth=0.9, capsize=0, label=FILTER_LABEL[flt])
        ax.set_xlim(-0.03, 1.03); ax.set_title(f"{VIEW_LABEL[v]}\n+ {MODEL_LABEL[m]}", fontsize=8)
        ax.set_xlabel("Recall (Wilson 95% interval)"); ax.grid(axis="y", visible=False)
        nfam = d[(d.view == v) & (d.model == m) & (d["filter"] == "none")].set_index("family")["n"]
        ax.set_yticks(list(y.values()), [f"{f} (n={int(nfam[f])})" + (", empty imports" if f == 31 else "") for f in y.keys()])
    np.atleast_1d(axes)[0].set_ylabel("Test family (ID)")
    fig.legend(handles=np.atleast_1d(axes)[0].get_legend_handles_labels()[0], loc="lower center",
               bbox_to_anchor=(0.5, -0.06), ncol=3)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig6_per_family_3configs")


def figS2_wave_transfer():
    d = pd.read_csv("results/p16/t18_replot/t18_figure_data.csv")
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.2))
    axes = axes.ravel(); axes[-1].axis("off")
    for ax, m in zip(axes, MODELS):
        g = d[d.model == m]
        ok = g.caught.astype(bool)
        ax.scatter(g.wave_score[ok], g.score[ok], s=8, color=S[0], alpha=0.45, linewidths=0, label="detected")
        ax.scatter(g.wave_score[~ok], g.score[~ok], s=14, color=S[1], alpha=0.9, linewidths=0.4, edgecolors="white", label="missed")
        if m in ("logreg", "linsvc", "lightgbm"):
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(MODEL_LABEL[m] + (" (symlog scale)" if m in ("logreg", "linsvc", "lightgbm") else ""))
        ax.set_xlabel("Benign-trained wave score")
        if m in ("rf", "linsvc"):
            ax.set_ylabel("Detector score")
    axes[0].legend(loc="lower right", handletextpad=0.2)
    fig.tight_layout()
    save(fig, "figS2_wave_transfer")


def _split_axis(ax):
    ax.set_xticks(range(4), [SPLIT_LABEL[s] for s in SPLITS], fontsize=6.8)
    ax.set_xlim(-0.35, 3.35)


def fig16_bodmas_2x2():
    hold = pd.read_csv("results/p16/e9_holdout_metrics.csv"); hold = hold[hold.feature_set == "minus_time"]
    batch = pd.read_csv("results/p16/e9_batch.csv")
    med = hold.groupby(["split", "model"])[["mcc", "auroc", "family_worst_auroc"]].median()
    models = ["rf", "lightgbm", "logreg"]
    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.4))
    axes = axes.ravel()
    for ax, (col, title) in zip(axes[:3], (("mcc", "(a) MCC at the default rule"), ("auroc", "(b) Pooled AUROC"),
                                          ("family_worst_auroc", "(c) Worst-family AUROC"))):
        for m in models:
            ys = [med.loc[(s, m), col] for s in SPLITS]
            ax.plot(range(4), ys, color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ms=5)
        ax.set_title(title); _split_axis(ax)
    axes[1].text(0.02, 0.04, "all values ≥ 0.996; axis zoomed", transform=axes[1].transAxes, fontsize=7, color=INK2)
    bm = batch.groupby(["split", "classifier"])[["observed_auroc", "full_sides_auroc"]].median()
    ax = axes[3]
    ax.axhline(0.5, color=AXIS, lw=0.9)
    for c in ("rf", "logreg"):
        ax.plot(range(4), [bm.loc[(s, c), "observed_auroc"] for s in SPLITS], color=MODEL_COLOR[c], marker=MODEL_MARKER[c], ms=5)
        ax.plot(range(4), [bm.loc[(s, c), "full_sides_auroc"] for s in SPLITS], color=MODEL_COLOR[c], marker=MODEL_MARKER[c],
                ms=5, mfc="white", lw=0.9, alpha=0.9)
    ax.set_title("(d) Benign-only batch AUROC"); _split_axis(ax)
    ax.legend(handles=[Line2D([], [], color=INK2, marker="o", ms=5, label="matched n = 634 per side"),
                       Line2D([], [], color=INK2, marker="o", mfc="white", lw=0.9, ms=5, label="full sides")],
              loc="upper left")
    fig.legend(handles=model_handles(models), loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    fig.tight_layout(h_pad=1.6)
    save(fig, "fig16_bodmas_2x2")


def fig16_bodmas_per_family():
    pf = pd.read_csv("results/p16/e9_per_family.csv")
    pf = pf[(pf.seed == 0) & (pf.feature_set == "minus_time")]
    models = ["rf", "lightgbm", "logreg"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.5), sharex=True, sharey=True)
    for ax, sp in zip(axes, SPLITS):
        for i, m in enumerate(models):
            g = pf[(pf.split == sp) & (pf.model == m)]
            ax.scatter(g.auroc, 2 - i + rng.uniform(-0.17, 0.17, len(g)), s=8, color=MODEL_COLOR[m],
                       marker=MODEL_MARKER[m], alpha=0.6, linewidths=0)
        ax.set_title(SPLIT_LABEL[sp].replace("\n", " ", 1), fontsize=7.5, fontweight="normal")
        ax.set_xlabel("Per-family AUROC"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks([2, 1, 0], [MODEL_LABEL[m] for m in models])
    axes[0].set_xlim(max(0.5, float(pf.auroc.min()) - 0.01), 1.003)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig16_bodmas_per_family")


def fig16_bodmas_blocks():
    hold = pd.read_csv("results/p16/e9_blocks_holdout_metrics.csv"); hold = hold[hold.feature_set == "minus_time"]
    gap = pd.read_csv("results/p16/e9_blocks_gap.csv"); batch = pd.read_csv("results/p16/e9_blocks_batch.csv")
    blocks = ["Header", "Section", "Imports", "ByteEntropy"]
    ncols = {"Header": 53, "Section": 255, "Imports": 1280, "ByteEntropy": 256}
    models = ["rf", "lightgbm", "logreg"]
    short = {"S0_closed": "B0", "S2_family_only": "B2", "S3_time_only": "B3", "S1_family_time": "B1"}
    fig, axes = plt.subplots(3, 4, figsize=(W2, 4.7), sharex=True)
    for j, blk in enumerate(blocks):
        h = hold[hold.block == blk].groupby(["split", "model"])[["auroc", "family_worst_auroc"]].median()
        gg = gap[(gap.block == blk) & (gap.k == 1)].set_index(["split", "model"])
        for m in models:
            axes[0, j].plot(range(4), [h.loc[(s, m), "auroc"] for s in SPLITS], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ms=4)
            axes[1, j].plot(range(4), [h.loc[(s, m), "family_worst_auroc"] for s in SPLITS], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ms=4)
            axes[2, j].plot(range(4), [gg.loc[(s, m), "gap_mcc_reweighted"] for s in SPLITS], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ms=4)
        axes[2, j].axhline(0, color=AXIS, lw=0.9)
        b1 = batch[(batch.block == blk) & (batch.split == "S1_family_time") & (batch.classifier == "rf")].observed_auroc.median()
        axes[0, j].set_title(f"{blk} ({ncols[blk]} columns)\nB1 batch AUROC {b1:.2f}", fontsize=7.5)
        axes[2, j].set_xticks(range(4), [short[s] for s in SPLITS])
    axes[0, 0].set_ylabel("Pooled AUROC"); axes[1, 0].set_ylabel("Worst-family AUROC")
    axes[2, 0].set_ylabel("LOFO − holdout MCC\n(common prior)")
    fig.legend(handles=model_handles(models), loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "fig16_bodmas_blocks")


def fig17_bodmas_crossed():
    e = pd.read_csv("results/p17/e10_effects.csv")
    e = e[e.metric == "mcc_reweighted"]
    per_rep = e.groupby(["feature_set", "repeat"])[["S00", "S01", "S10", "S11", "EMG", "interaction"]].median()
    sets = [("minus_time", "Full vector (2,372)"), ("blk_Header", "Header block"), ("blk_Section", "Section block"),
            ("blk_Imports", "Imports block"), ("blk_ByteEntropy", "Byte-entropy block")]
    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.7), sharey=True)
    for ax, (fs, title) in zip(axes, sets):
        g = per_rep.loc[fs]
        q = lambda c: (g[c].median(), g[c].median() - g[c].min(), g[c].max() - g[c].median())
        for cells, c, mk, lab, dx in ((("S00", "S01"), S[0], "o", "seen families", -0.04),
                                      (("S10", "S11"), S[1], "s", "held-out families (same identities)", 0.04)):
            mids = [q(cc) for cc in cells]
            ax.errorbar(np.array([0, 1]) + dx, [m[0] for m in mids], yerr=[[m[1] for m in mids], [m[2] for m in mids]],
                        color=c, marker=mk, ms=5, lw=1.5, elinewidth=0.9, capsize=0, label=lab)
        em = q("EMG")
        ax.errorbar([1.32], [em[0]], yerr=[[em[1]], [em[2]]], color=S[2], marker="D", ms=5, elinewidth=0.9, capsize=0,
                    ls="", label="emerging families (B1)")
        ax.set_xticks([0, 1], ["training\nwindow", "later\nwindow"]); ax.set_xlim(-0.35, 1.55)
        ax.set_title(title, fontsize=7.5)
        ax.text(0.03, 0.03, f"I = {g['interaction'].median():+.3f}", transform=ax.transAxes, fontsize=7, color=INK2)
    axes[0].set_ylabel("MCC at the common prior")
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig17_bodmas_crossed")


def fig18_null_controls():
    t26 = pd.read_csv("results/p17/t26_threshold_null_draws.csv")
    s26 = pd.read_csv("results/p17/t26_threshold_null_summary.csv").set_index("quantity").value
    obs26 = float(s26["observed: own-threshold gain (T15, 15 families)"])
    t31 = pd.read_csv("results/p17/t31_ablation_null_ext.csv")
    s31 = pd.read_csv("results/p17/t31_ablation_null_ext_summary.csv")
    draws = t31[(t31.null == "uniform") & (t31.model == "rf")].groupby("draw").mcc.median()
    r = s31[(s31.null == "uniform") & (s31.model == "rf")].set_index("config")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5))
    a.hist(t26.stat_family, bins=30, color=NEUTRAL, edgecolor="white", linewidth=0.6)
    a.axvline(obs26, color=S[1], lw=1.8)
    a.text(obs26, a.get_ylim()[1] * 0.92, f" observed {obs26:.3f}", color=INK, fontsize=7.5, va="top")
    a.axvline(t26.stat_family.median(), color=INK2, lw=0.9)
    a.text(t26.stat_family.median(), a.get_ylim()[1] * 0.97, f"null median {t26.stat_family.median():.3f} ", ha="right",
           va="top", fontsize=7, color=INK2)
    a.set_xlabel("Gain of family-specific oracle thresholds (MCC)"); a.set_ylabel("Permutations")
    a.set_title("(a) Family labels permuted (1,000)"); a.grid(axis="x", visible=False)
    a.set_xlim(min(t26.stat_family.min(), 0.08) - 0.003, obs26 + 0.02)
    b.hist(draws, bins=30, color=NEUTRAL, edgecolor="white", linewidth=0.6)
    obs = float(r.loc["minus_BOTH", "observed_mcc"]); full = float(r.loc["full", "observed_mcc"])
    b.axvline(obs, color=S[1], lw=1.8); b.axvline(full, color=S[0], lw=1.8)
    ytop = b.get_ylim()[1]
    b.text(obs, ytop * 0.92, f" designated 30 removed\n {obs:.3f} (p = {float(r.loc['minus_BOTH', 'p_perm']):.2f})",
           fontsize=7, va="top", color=INK)
    b.text(full, ytop * 0.92, f"no removal \n{full:.3f} ", fontsize=7, va="top", ha="right", color=INK)
    b.set_xlabel("Random-forest MCC, 30 random columns removed"); b.set_ylabel("Draws")
    b.set_title("(b) Block-matched random removals (500)"); b.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig18_null_controls")


FIGURES = {f.__name__: f for f in (fig1_taxonomy, fig2_p_dead_vs_fs, fig5_batch_separability, fig7_heatmap_two_levels,
                                   fig7_lkfo_curve, figS1_family23, fig6_per_family_3configs, figS2_wave_transfer,
                                   fig16_bodmas_2x2, fig16_bodmas_per_family, fig16_bodmas_blocks,
                                   fig17_bodmas_crossed, fig18_null_controls)}


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    for name, f in FIGURES.items():
        if a.only and name not in a.only:
            continue
        f()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
