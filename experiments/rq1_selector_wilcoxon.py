"""P6.3 — Are any of the filter-vs-none differences statistically real?

Phase 4 reported filter effects as median MCC deltas, some tiny (+-0.01) and a
few large (chi2_topk costing 0.07 on imported_dll). Without a paired test those
numbers cannot support any claim, in either direction — including the claim the
paper most wants to make, that MFS is *safe* (never significantly worse than not
filtering).

Design:
- Pairing is by LOFO fold: each of the 125 (held_family, gw_fold) rounds gives
  one paired observation between a filter and 'none', on identical data.
- Seeds are averaged per fold first, so a model with 10 seeds contributes one
  value per fold, not ten (which would fake 10x the sample size).
- Two-sided Wilcoxon signed-rank per (view, model, filter).
- Holm correction across the 7 filters compared within each (view, model),
  which is the family of tests a reader interprets together.
- Effect size: Cliff's delta (non-parametric, threshold-free) plus the matched
  r = Z / sqrt(N) so either convention is available.

Reads only committed M1 logs; fits nothing and never touches test data.

Outputs: results/p6/p63_wilcoxon.csv

Phase 7 (audit B1): the column formerly named "cliffs_delta" is now
"paired_sign_stat"; "cliffs_delta" is the standard all-pairs definition and
"mean_paired_diff" is reported alongside the median. The Phase 6 CSV keeps the
old semantics under the old name; the family-level re-analysis lives in
experiments/rq1_selector_stats_two_levels.py -> results/p7/., figures/fig6_heatmap_delta_sig.pdf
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
from scipy.stats import norm, wilcoxon

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.models import MODEL_NAMES
from effdim.plotting import Plotter

logger = logging.getLogger(__name__)

FILTERS = ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]
ALL_FILTERS = ["none"] + FILTERS
FOLD_KEYS = ["held_family", "gw_fold"]


def _fold_means(e3_dir: Path, view: str, filter_name: str, model: str) -> pd.Series | None:
    """One MCC per LOFO fold: mean over seeds, indexed by (held_family, gw_fold)."""
    path = e3_dir / f"{view}_{filter_name}_{model}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["mcc"].notna()]
    if df.empty:
        return None
    return df.groupby(FOLD_KEYS)["mcc"].mean()


def paired_sign_stat(a: np.ndarray, b: np.ndarray) -> float:
    """(#pairs with a > b - #pairs with a < b) / n, on the paired vectors.

    This is what Phase 6 mislabelled "cliffs_delta" (audit B1). It is a
    paired sign statistic, not Cliff's delta: on imported_dll+rf it reads
    -0.59 for MFS vs none while the real Cliff's delta is -0.12.
    """
    diff = a - b
    n = len(diff)
    if n == 0:
        return float("nan")
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / n)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta proper: P(a_i > b_j) - P(a_i < b_j) over ALL cross pairs (i, j)."""
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float((np.sum(a > b) - np.sum(a < b)) / (a.size * b.size))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def build(views: list[str], e3_dir: Path) -> pd.DataFrame:
    rows = []
    for view in views:
        for model in MODEL_NAMES:
            base = _fold_means(e3_dir, view, "none", model)
            if base is None:
                logger.warning("no 'none' baseline for %s/%s — skipping", view, model)
                continue

            block = []
            for filter_name in FILTERS:
                cur = _fold_means(e3_dir, view, filter_name, model)
                if cur is None:
                    continue
                joined = pd.concat([base.rename("none"), cur.rename("filt")], axis=1, join="inner").dropna()
                a = joined["filt"].to_numpy()
                b = joined["none"].to_numpy()
                n = len(a)
                diff = a - b

                if np.allclose(diff, 0):
                    # Wilcoxon is undefined when every pair is tied; report it as such
                    # rather than letting scipy raise or emit a meaningless p.
                    stat, p, z = np.nan, 1.0, 0.0
                else:
                    stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
                    # Normal approximation for the effect size r = Z/sqrt(N).
                    nz = int(np.sum(diff != 0))
                    mean_w = nz * (nz + 1) / 4.0
                    sd_w = np.sqrt(nz * (nz + 1) * (2 * nz + 1) / 24.0)
                    z = (stat - mean_w) / sd_w if sd_w > 0 else 0.0
                    p = float(p)

                block.append(
                    {
                        "view": view, "model": model, "filter": filter_name, "n_folds": n,
                        "median_none": float(np.median(b)), "median_filter": float(np.median(a)),
                        "delta_median": float(np.median(a) - np.median(b)),
                        "median_of_paired_diff": float(np.median(diff)),
                        "wilcoxon_stat": float(stat) if stat == stat else np.nan,
                        "p_raw": float(p),
                        "effect_r": float(abs(z) / np.sqrt(n)) if n else np.nan,
                        "mean_paired_diff": float(np.mean(diff)),
                        "paired_sign_stat": paired_sign_stat(a, b),
                        "cliffs_delta": cliffs_delta(a, b),
                    }
                )

            if not block:
                continue
            adj = holm([r["p_raw"] for r in block])
            for r, pa in zip(block, adj):
                r["p_holm"] = float(pa)
                r["significant_holm_0.05"] = bool(pa < 0.05)
                # Paired, like the test that produced p_holm. `delta_median` is the
                # difference of two medians and disagreed in sign with the paired
                # median in five cells of the sibling t12 analysis (Appendix C.3).
                dd = r["median_of_paired_diff"] or r["mean_paired_diff"]
                r["direction"] = "better" if dd > 0 else ("worse" if dd < 0 else "tie")
            rows.extend(block)

    return pd.DataFrame(rows)


def plot_heatmap(table: pd.DataFrame, out_path: Path) -> None:
    views = sorted(table["view"].unique())
    fig, axes = plt.subplots(1, len(views), figsize=(4.4 * len(views), 4.6), squeeze=False)
    axes = axes[0]
    vmax = float(np.nanmax(np.abs(table["delta_median"]))) or 1e-6

    im = None
    for panel, (ax, view) in enumerate(zip(axes, views)):
        sub = table[table["view"] == view]
        delta = sub.pivot(index="filter", columns="model", values="delta_median").reindex(FILTERS)
        sig = sub.pivot(index="filter", columns="model", values="significant_holm_0.05").reindex(FILTERS)
        # Non-significant cells are faded by blending toward white via alpha.
        alpha = np.where(sig.to_numpy().astype(bool), 1.0, 0.25)
        im = ax.imshow(delta.to_numpy(), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", alpha=alpha)
        ax.set_xticks(range(len(delta.columns)))
        ax.set_xticklabels(delta.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(delta.index)))
        # Only the leftmost panel carries filter names; otherwise they overlap the
        # neighbouring panel's cells.
        ax.set_yticklabels(delta.index if panel == 0 else [], fontsize=8)
        ax.set_title(view, fontsize=10)
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                v = delta.to_numpy()[i, j]
                if np.isnan(v):
                    continue
                is_sig = bool(sig.to_numpy()[i, j])
                ax.text(
                    j, i, f"{v:+.2f}", ha="center", va="center",
                    fontsize=7.5 if is_sig else 6.5,
                    fontweight="bold" if is_sig else "normal",
                    color="black" if is_sig else "#777777",
                )
                if is_sig:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", lw=1.6))

    fig.colorbar(im, ax=axes.tolist(), label="Delta median MCC (filter - none)", shrink=0.8)
    fig.suptitle(
        "P6.3 — Delta MCC vs 'none' on M1; bold + boxed = Wilcoxon signed-rank significant after Holm (p<0.05)",
        fontsize=11,
    )
    Plotter().save(fig, out_path)


def report(table: pd.DataFrame) -> None:
    sig = table[table["significant_holm_0.05"]]
    print(f"\nSignificant cells (Holm p<0.05): {len(sig)}/{len(table)}")

    print("\n(a) chi2_topk on imported_dll — is the harm significant?")
    q = table[(table["view"] == "imported_dll") & (table["filter"] == "chi2_topk")]
    print(q[["model", "delta_median", "p_holm", "effect_r", "cliffs_delta", "significant_holm_0.05"]]
          .round(4).to_string(index=False))

    print("\n(b) MFS significantly BETTER than none — any combination?")
    better = table[(table["filter"] == "mfs") & table["significant_holm_0.05"] & (table["delta_median"] > 0)]
    print("none" if better.empty else better[["view", "model", "delta_median", "p_holm", "cliffs_delta"]]
          .round(4).to_string(index=False))

    print("\n(c) MFS significantly WORSE than none — any combination?  [the 'MFS is safe' claim]")
    worse = table[(table["filter"] == "mfs") & table["significant_holm_0.05"] & (table["delta_median"] < 0)]
    print("none" if worse.empty else worse[["view", "model", "delta_median", "p_holm", "cliffs_delta"]]
          .round(4).to_string(index=False))

    print("\nPer-filter tally across the 20 (view, model) combinations:")
    # A cell can be significant yet have a delta_median of exactly 0 (the median of the
    # paired differences is not the difference of medians), so count that case separately
    # instead of hiding it in the not-significant column.
    tally = (
        table.assign(
            sig_better=table["significant_holm_0.05"] & (table["delta_median"] > 0),
            sig_worse=table["significant_holm_0.05"] & (table["delta_median"] < 0),
            sig_zero_median=table["significant_holm_0.05"] & (table["delta_median"] == 0),
            not_significant=~table["significant_holm_0.05"],
        )
        .groupby("filter")[["sig_better", "sig_worse", "sig_zero_median", "not_significant"]].sum()
        .reindex(FILTERS)
    )
    print(tally.to_string())


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--out", type=Path, default=Path("results/p6/p63_wilcoxon.csv"))
    args = parser.parse_args(argv)

    table = build(args.views, args.e3_dir)
    ResultsWriter.write_summary(table, args.out)
    report(table)
    plot_heatmap(table, Path("figures/fig6_heatmap_delta_sig.pdf"))


if __name__ == "__main__":
    main()
