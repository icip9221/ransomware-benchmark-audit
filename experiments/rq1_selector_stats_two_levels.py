"""T3 — filter-vs-none statistics at two levels (Phase 7; audit B1/B2).

(a) fold level (125 LOFO folds, mean over seeds first) — as in P6.3;
(b) family level: mean over the 5 goodware folds within each held-out family
    -> 25 paired values (the 5 folds of one family share 100% of its
    ransomware test samples, so folds are not independent units);
(c) optional mixed-effects check: MCC ~ filter + (1 | family), statsmodels MixedLM.
For every (view, model, filter) we report Wilcoxon (zero_method='wilcox'),
Holm within (view, model), true Cliff's delta (all cross pairs), the paired
sign statistic (what P6.3 called "cliffs_delta"), and mean/median paired diff.

Inputs: results/e3/*.csv (4 single views) and results/p6/p65_combined4_m1.csv
(combined4). Outputs: results/p7/t3_stats_two_levels.csv, t3_tally.csv,
t3_family23.csv, figures/fig7_heatmap_two_levels.pdf. Train-only.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from effdim.experiment import ResultsWriter

logger = logging.getLogger(__name__)
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
MODELS = ["logreg", "linsvc", "knn", "rf", "lightgbm"]
FILTERS = ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]
C4_FILTERS = ["mfs", "chi2_topk", "l1_lr", "oracle_a"]


def holm(p):
    p = np.asarray(p, dtype=float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cliffs_delta(a, b):
    a = np.asarray(a, float)[:, None]; b = np.asarray(b, float)[None, :]
    return float((np.sum(a > b) - np.sum(a < b)) / (a.size * b.size))


def load_e3(view, filt, model):
    d = pd.read_csv(f"results/e3/{view}_{filt}_{model}.csv"); return d[d.mcc.notna()]


def load_c4(filt, model):
    d = pd.read_csv("results/p6/p65_combined4_m1.csv"); d = d[(d["filter"] == filt) & (d.model == model) & d.mcc.notna()]
    return d


def paired(df_f, df_n, level):
    keys = ["held_family", "gw_fold"] if level == "fold" else ["held_family"]
    a = df_f.groupby(keys).mcc.mean(); b = df_n.groupby(keys).mcc.mean()
    j = pd.concat([a.rename("f"), b.rename("n")], axis=1, join="inner").dropna()
    return j["f"].to_numpy(), j["n"].to_numpy(), j


def one_cell(view, model, filt, df_f, df_n):
    out = {}
    for level in ("fold", "family"):
        a, b, _ = paired(df_f, df_n, level); d = a - b
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox").pvalue)
        out[level] = dict(n=len(d), p_raw=p, delta_median=float(np.median(a) - np.median(b)), median_paired_diff=float(np.median(d)),
                          mean_paired_diff=float(d.mean()), paired_sign_stat=float((np.sum(d > 0) - np.sum(d < 0)) / len(d)),
                          cliffs_delta=cliffs_delta(a, b), n_zero_diff=int((d == 0).sum()))
    return out


def mixed_effects(df_f, df_n):
    """MixedLM: mcc ~ is_filter + (1 | held_family), on fold-level means; returns (coef, p)."""
    try:
        import statsmodels.formula.api as smf
    except Exception:  # noqa: BLE001
        return np.nan, np.nan
    a = df_f.groupby(["held_family", "gw_fold"]).mcc.mean().rename("mcc").reset_index().assign(is_filter=1)
    b = df_n.groupby(["held_family", "gw_fold"]).mcc.mean().rename("mcc").reset_index().assign(is_filter=0)
    d = pd.concat([a, b], ignore_index=True)
    if d.mcc.std() < 1e-12:
        return 0.0, 1.0
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm("mcc ~ is_filter", d, groups=d["held_family"]).fit(reml=True, method="lbfgs")
        return float(r.params["is_filter"]), float(r.pvalues["is_filter"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("MixedLM failed: %s", exc); return np.nan, np.nan


def build():
    rows = []
    specs = [(v, m, f, lambda v=v, f=f, m=m: load_e3(v, f, m), lambda v=v, m=m: load_e3(v, "none", m)) for v in VIEWS for m in MODELS for f in FILTERS]
    specs += [("combined4", m, f, lambda f=f, m=m: load_c4(f, m), lambda m=m: load_c4("none", m)) for m in MODELS for f in C4_FILTERS]
    by_block: dict = {}
    for v, m, f, lf, ln in specs:
        df_f, df_n = lf(), ln()
        if df_f.empty or df_n.empty:
            continue
        cell = one_cell(v, m, f, df_f, df_n); coef, pme = mixed_effects(df_f, df_n)
        r = {"view": v, "model": m, "filter": f, "n_seeds": int(df_f.seed.nunique()), "mixedlm_coef": coef, "mixedlm_p": pme}
        for level, s in cell.items():
            for k, val in s.items():
                r[f"{level}_{k}"] = val
        by_block.setdefault((v, m), []).append(r)
    for (v, m), block in by_block.items():
        for level in ("fold", "family"):
            adj = holm([r[f"{level}_p_raw"] for r in block])
            for r, pa in zip(block, adj):
                r[f"{level}_p_holm"] = float(pa); r[f"{level}_sig"] = bool(pa < 0.05)
        rows.extend(block)
    return pd.DataFrame(rows)


def tally(t):
    out = []
    for level in ("fold", "family"):
        sig = t[f"{level}_sig"]; dm = t[f"{level}_median_paired_diff"]
        for by in ("filter", "model"):
            g = t.assign(win=sig & (dm > 0), loss=sig & (dm < 0), zero=sig & (dm == 0)).groupby(by)[["win", "loss", "zero"]].sum()
            for idx, r in g.iterrows():
                out.append({"level": level, "by": by, "name": idx, "sig_better": int(r.win), "sig_worse": int(r.loss), "sig_zero_median": int(r.zero)})
    return pd.DataFrame(out)


def family23():
    f = load_e3("imported_dll", "mfs", "rf"); n = load_e3("imported_dll", "none", "rf")
    a = f.groupby("held_family").mcc.mean().rename("mfs"); b = n.groupby("held_family").mcc.mean().rename("none")
    tab = pd.concat([b, a], axis=1); tab["diff"] = tab.mfs - tab.none
    # which columns does MFS drop that none keeps, for the family-23 fold (fit split as E3)
    from sklearn.model_selection import train_test_split
    from effdim.load import ViewLoader
    from effdim.lofo import LofoSplitter
    from effdim.filters import MFSSelector
    import yaml
    view = ViewLoader().load("imported_dll"); p = yaml.safe_load(open("configs/locked.yaml"))["imported_dll"]
    hf, gf, tr, te = [r for r in LofoSplitter(5, 0).split(view.y_tr, view.fam_tr) if r[0] == 23 and r[1] == 0][0]
    fit_idx, _ = train_test_split(tr, test_size=0.15, random_state=0, stratify=view.y_tr[tr])
    sel = MFSSelector(m=p["m"], tau=p["tau"], delta=p["delta"]).fit(view.X_tr[fit_idx], view.y_tr[fit_idx], family=view.fam_tr[fit_idx])
    X23 = view.X_tr[view.fam_tr == 23].toarray(); present = (X23 != 0).mean(0)
    dropped = np.where(~sel.mask_ & (present > 0))[0]
    Xf = view.X_tr[fit_idx].toarray(); yf = view.y_tr[fit_idx]
    cols = pd.DataFrame({"column": view.cols[dropped], "frac_family23_present": present[dropped].round(3),
                         "FS_tau": sel.family_support_[dropped], "DF_GW": sel.df_gw_[dropped].round(4),
                         "n_train_gw_present": (Xf[yf == 0][:, dropped] != 0).sum(0), "n_train_rw_present": (Xf[yf == 1][:, dropped] != 0).sum(0)})
    return tab.reset_index(), cols


VIEW_LABEL = {"header": "Header", "entropy": "Entropy", "imported_dll": "DLL import",
              "function_call": "API functions", "combined4": "Combined-4"}
FILTER_LABEL = {"df_topk": "DF-top-k", "var_topk": "Variance-top-k", "chi2_topk": "\u03c7\u00b2-top-k",
                "mi_topk": "MI-top-k", "l1_lr": "L1-LR", "mfs": "MFS", "oracle_a": "Oracle-A"}
MODEL_LABEL = {"logreg": "LogReg", "linsvc": "Lin-SVM", "knn": "kNN", "rf": "RF", "lightgbm": "LightGBM"}


def plot(t, path):
    """Two panels, one per inferential unit, sharing one set of row labels.

    The quantity is the **mean** paired difference, not the median: at fold level
    the median is exactly zero in 91 of 160 cells because ties dominate, which
    would render the left panel almost blank. Tables 5 and A8 report the median,
    the significance dots come from the paired Wilcoxon, and the caption says so.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    views = VIEWS + ["combined4"]
    order = [(v, f) for v in views for f in (FILTERS if v != "combined4" else C4_FILTERS)]
    labels = [FILTER_LABEL[f] for _, f in order]

    grids, sigs = {}, {}
    for level in ("fold", "family"):
        grids[level] = np.array([[t[(t.view == v) & (t["filter"] == f)].set_index("model")
                                  [f"{level}_mean_paired_diff"].get(m, np.nan) for m in MODELS]
                                 for v, f in order])
        sigs[level] = np.array([[bool(t[(t.view == v) & (t["filter"] == f)].set_index("model")
                                      [f"{level}_sig"].get(m, False)) for m in MODELS]
                                for v, f in order])

    # Effects span two orders of magnitude (|delta| from 0.0002 to 0.117). A linear
    # scale either clips the kNN cells or washes out everything else, so the colour
    # scale is linear within +/-0.01 and logarithmic outside it. Nothing is clipped.
    from matplotlib.colors import SymLogNorm
    finite = np.concatenate([g[np.isfinite(g)] for g in grids.values()])
    lim = float(np.ceil(np.abs(finite).max() * 100) / 100)
    norm = SymLogNorm(linthresh=0.01, linscale=0.9, vmin=-lim, vmax=lim, base=10)
    ticks = [-0.1, -0.05, -0.02, -0.01, 0, 0.01, 0.02, 0.05]
    ticks = [x for x in ticks if abs(x) <= lim]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 9.4), sharey=True,
                             gridspec_kw={"wspace": 0.06, "left": 0.30, "right": 0.88,
                                          "top": 0.93, "bottom": 0.155})
    for ax, level in zip(axes, ("fold", "family")):
        M, S = grids[level], sigs[level]
        im = ax.imshow(M, cmap="RdBu", norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if S[i, j]:
                    ax.plot(j, i, marker="o", ms=4.4, mfc="white", mec="black",
                            mew=0.9, linestyle="none")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODELS], rotation=30, ha="right", fontsize=9)
        ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        n = "125 folds" if level == "fold" else "25 families"
        ax.set_title(f"{'Fold' if level == 'fold' else 'Family'} level  (n = {n})",
                     fontsize=11, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels, fontsize=8.5)

    # View grouping: a rule between blocks and the view name in the outer margin.
    bounds, i = [], 0
    for v in views:
        k = len(FILTERS if v != "combined4" else C4_FILTERS)
        bounds.append((v, i, i + k - 1)); i += k
    for ax in axes:
        for _, lo, _ in bounds[1:]:
            ax.axhline(lo - 0.5, color="0.25", linewidth=1.1)
    for v, lo, hi in bounds:
        axes[0].text(-0.315, (lo + hi) / 2, VIEW_LABEL[v], transform=
                     axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=10, fontweight="bold")

    cb = fig.colorbar(im, ax=axes, fraction=0.024, pad=0.02, ticks=ticks)
    cb.ax.set_yticklabels([("0" if x == 0 else f"{x:+g}") for x in ticks])
    cb.set_label("Mean paired \u0394 MCC  (filter \u2212 no filter)", fontsize=9.5)
    cb.ax.tick_params(labelsize=8)

    fig.legend(handles=[
        Line2D([], [], marker="o", ms=5, mfc="white", mec="black", mew=0.9,
               linestyle="none", label="Holm-corrected $p$ < 0.05")],
        loc="lower center", ncol=1, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.012))
    fig.text(0.5, 0.055, "blue = filter helps   \u00b7   red = filter harms   \u00b7   "
             "colour is linear within \u00b10.01 and logarithmic outside it",
             ha="center", fontsize=8.5, color="0.3")

    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO)
    out = Path("results/p7"); out.mkdir(parents=True, exist_ok=True)
    t = build(); ResultsWriter.write_summary(t, out / "t3_stats_two_levels.csv")
    ta = tally(t); ResultsWriter.write_summary(ta, out / "t3_tally.csv")
    f23, cols = family23(); ResultsWriter.write_summary(f23, out / "t3_family23_mcc_by_family.csv"); ResultsWriter.write_summary(cols, out / "t3_family23_dropped_columns.csv")
    plot(t, Path("figures/fig7_heatmap_two_levels.pdf"))
    print("significant cells: fold", int(t.fold_sig.sum()), "family", int(t.family_sig.sum()), "both", int((t.fold_sig & t.family_sig).sum()), "of", len(t))
    print(ta.pivot_table(index=["by", "name"], columns="level", values=["sig_better", "sig_worse"]).to_string())
    print("\nfamily 23 dll+rf:\n", f23[f23.held_family == 23].round(3).to_string(index=False)); print(cols.to_string(index=False))
    me = t[t.mixedlm_p.notna()]; print(f"\nMixedLM: {int((me.mixedlm_p<0.05).sum())}/{len(me)} cells p<0.05 (uncorrected)")


if __name__ == "__main__":
    main()
