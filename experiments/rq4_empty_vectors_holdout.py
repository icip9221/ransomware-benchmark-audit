"""P6.7 — the test side of E8, and LOFO_dead broken out per held-out family.

Two loose ends from Phase 5.

(a) E8 only removed the 52 empty-vector samples on the TRAIN side, so it never
    asked what those samples do to the test score. On imported_dll and
    function_call an empty vector means static extraction produced nothing, so
    the model is being asked to classify a row of zeros. Splitting the M3 test
    set into empty (48 samples, 34 of them family 31) and non-empty shows how
    much of the reported performance is decided by rows carrying no signal at
    all.

(b) lofo_dead averages over 125 rounds, which hides *which* held-out family
    kills which columns. The per-family matrix answers "which family collapses
    the feature space hardest", and connects to the calibration gap P6.2/RQ2
    found on imported_dll.

(a) reads saved M3 predictions (registered post-hoc, no refitting); (b) is
train-only.

Outputs: results/m3_posthoc/p67_empty_split.csv,
         results/p6/p67_lofo_dead_by_family.csv,
         figures/fig6_lofo_dead_family_heatmap.pdf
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

from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.lofo import LofoSplitter, _col_is_constant
from effdim.metrics import wilson_ci
from effdim.plotting import Plotter
from effdim.posthoc import load_locked, record

logger = logging.getLogger(__name__)

EMPTY_SPLIT_CONFIGS = [("imported_dll", "knn"), ("function_call", "knn")]
FILTERS = ["none", "mfs", "chi2_topk"]
LOFO_DEAD_VIEWS = ["imported_dll", "entropy"]
TOP_N_COLUMNS = 60


def empty_vector_ids() -> set[int]:
    """IDs whose imported_dll AND function_call vectors are both entirely zero."""
    dll = ViewLoader().load("imported_dll")
    fc = ViewLoader().load("function_call")

    def empty(X) -> np.ndarray:
        return np.asarray((X != 0).sum(axis=1)).ravel() == 0

    dll_map = dict(zip(np.concatenate([dll.ids_tr, dll.ids_te]).tolist(),
                       np.concatenate([empty(dll.X_tr), empty(dll.X_te)]).tolist()))
    fc_map = dict(zip(np.concatenate([fc.ids_tr, fc.ids_te]).tolist(),
                      np.concatenate([empty(fc.X_tr), empty(fc.X_te)]).tolist()))
    return {i for i in set(dll_map) & set(fc_map) if dll_map[i] and fc_map[i]}


def empty_split_table(preds: pd.DataFrame, empty_ids: set[int]) -> pd.DataFrame:
    rows = []
    for view, model in EMPTY_SPLIT_CONFIGS:
        for filt in FILTERS:
            sub = preds[
                (preds["view"] == view) & (preds["model"] == model)
                & (preds["filter"] == filt) & (preds["seed"] == 0)
            ]
            if sub.empty:
                continue
            sub = sub.assign(is_empty=sub["id"].isin(empty_ids))
            for is_empty, g in sub.groupby("is_empty"):
                rw, gw = g[g["y_true"] == 1], g[g["y_true"] == 0]
                tp, n_rw = int((rw["y_pred"] == 1).sum()), len(rw)
                fp, n_gw = int((gw["y_pred"] == 1).sum()), len(gw)
                rlo, rhi = wilson_ci(tp, n_rw) if n_rw else (np.nan, np.nan)
                flo, fhi = wilson_ci(fp, n_gw) if n_gw else (np.nan, np.nan)
                rows.append(
                    {
                        "view": view, "model": model, "filter": filt,
                        "group": "empty_vector" if is_empty else "non_empty",
                        "n_samples": len(g), "n_ransomware": n_rw, "n_goodware": n_gw,
                        "n_family31": int((g["family"] == 31).sum()),
                        "recall": tp / n_rw if n_rw else np.nan,
                        "recall_ci_lo": rlo, "recall_ci_hi": rhi,
                        "fpr": fp / n_gw if n_gw else np.nan,
                        "fpr_ci_lo": flo, "fpr_ci_hi": fhi,
                    }
                )
    return pd.DataFrame(rows)


def lofo_dead_by_family(view_name: str, n_gw_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Fraction of goodware folds in which each column is constant, per held-out family."""
    view = ViewLoader().load(view_name)
    counts: dict[int, np.ndarray] = {}
    folds: dict[int, int] = {}
    for held_family, _gw_fold, _tr, test_idx in LofoSplitter(n_gw_folds, seed).split(view.y_tr, view.fam_tr):
        dead = _col_is_constant(view.X_tr[test_idx]).astype(float)
        counts[held_family] = counts.get(held_family, np.zeros(len(dead))) + dead
        folds[held_family] = folds.get(held_family, 0) + 1
    mat = pd.DataFrame({f: counts[f] / folds[f] for f in sorted(counts)}, index=view.cols)
    mat.index.name = "column"
    return mat


def plot_heatmap(mat: pd.DataFrame, view_name: str, out_path: Path) -> None:
    # Rank columns by how much their death rate varies across families: a column
    # that is always dead (or never dead) says nothing about which family hurts.
    spread = mat.std(axis=1)
    top = mat.loc[spread.sort_values(ascending=False).index[:TOP_N_COLUMNS]]

    fig, ax = plt.subplots(figsize=(11, 0.17 * len(top) + 3))
    im = ax.imshow(top.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(top.columns)))
    ax.set_xticklabels(top.columns, fontsize=7)
    ax.set_xlabel("held-out train family")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([str(c)[:38] for c in top.index], fontsize=5.5)
    ax.set_title(
        f"P6.7 — LOFO_dead per held-out family, view '{view_name}'\n"
        f"top {TOP_N_COLUMNS} columns by across-family variation; dark = column is constant on that family",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax, label="fraction of goodware folds where the column is constant", shrink=0.6)
    Plotter().save(fig, out_path)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)

    empty_ids = empty_vector_ids()
    logger.info("empty-vector IDs (dll AND function_call both all-zero): %d", len(empty_ids))

    preds = pd.read_csv(args.predictions)
    split = empty_split_table(preds, empty_ids)
    print("\n=== P6.7a — M3 performance split by empty vs non-empty test vectors ===")
    print(split.round(4).to_string(index=False))
    ResultsWriter.write_summary(split, Path("results/m3_posthoc/p67_empty_split.csv"))
    record(
        name="p67_empty_split",
        purpose=(
            "Split the M3 test set into samples whose imported_dll AND function_call vectors are both "
            "entirely zero (static extraction failure) versus the rest, and report recall/FPR for each "
            "group, to show how much of the reported score is decided by rows carrying no signal."
        ),
        config_used={"configs": EMPTY_SPLIT_CONFIGS, "filters": FILTERS, "seed": 0,
                     "locked_params": load_locked()},
        outputs=["results/m3_posthoc/p67_empty_split.csv"],
        notes="Reads saved M3 predictions; nothing refitted.",
    )

    frames = []
    for v in LOFO_DEAD_VIEWS:
        logger.info("P6.7b — LOFO_dead by family for view '%s'", v)
        mat = lofo_dead_by_family(v)
        plot_heatmap(mat, v, Path(f"figures/fig6_lofo_dead_family_heatmap_{v}.pdf"))
        long = mat.reset_index().melt(id_vars="column", var_name="held_family", value_name="lofo_dead")
        long.insert(0, "view", v)
        frames.append(long)

        per_family = mat.mean(axis=0).sort_values(ascending=False)
        print(f"\n=== families that kill the most columns, view '{v}' (mean LOFO_dead over columns) ===")
        print(per_family.head(5).round(4).to_string())
        print(f"    ... least: {per_family.tail(3).round(4).to_dict()}")

    ResultsWriter.write_summary(pd.concat(frames, ignore_index=True),
                                Path("results/p6/p67_lofo_dead_by_family.csv"))


if __name__ == "__main__":
    main()
