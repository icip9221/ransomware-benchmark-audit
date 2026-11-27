"""T1 — Leave-k-Families-Out (LkFO) on train only: does pooling k new families
under one threshold reproduce the M1 -> M3 gap? (Phase 7; audit V4 mechanism 1)

Protocol: for k in {1, 5, 10, 15}, each iteration draws k of the 25 train RW
families (without replacement, rng seeded by the iteration index) as the
held-out set, together with one of the 5 goodware folds of LofoSplitter
(same KFold(shuffle, seed=0) as M1). k = 1 iterates over all 25 families
(identical rounds to M1, recomputed here so that fpr uses the same
definition as k > 1). Filter 'none', 5 models, 10 seeds for rf/lightgbm,
selector/scaler fit on the fold's 85% fit split exactly like E3
(legacy_order=True so numbers are comparable to M1/M3 as run).

Per fold x model x seed we record: mcc (predict()), pooled_auroc, auroc
(= pooled), per_family_auroc_median (each held-out family vs the goodware
fold), fpr (predict() false-positive rate on the goodware fold), n_test.

Train-only: never reads X_te. Output: results/p7/t1_lkfo.csv (+ per-view
partial files t1_lkfo_<view>.csv), summary results/p7/t1_lkfo_summary.csv,
figure figures/fig7_lkfo_curve.pdf.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import matthews_corrcoef, roc_auc_score

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.plotting import model_label, view_label
from effdim.lofo import LofoSplitter
from effdim.metrics import decision_scores
from effdim.models import MODEL_NAMES, SEEDED_MODELS, cast_for_model, make_model
from experiments.pipeline_lofo_m1 import _prepare_fold

logger = logging.getLogger(__name__)
KS = (1, 5, 10, 15)


def lkfo_rounds(y_tr, fam_tr, k: int, n_iter: int, n_gw_folds: int = 5, seed: int = 0):
    """Yield (k, iter, gw_fold, held_families, train_idx, test_idx)."""
    y_tr = np.asarray(y_tr); fam_tr = np.asarray(fam_tr)
    families = sorted(np.unique(fam_tr[y_tr == 1]).tolist())
    gw_idx = np.where(y_tr == 0)[0]
    from sklearn.model_selection import KFold
    gw_folds = list(KFold(n_splits=n_gw_folds, shuffle=True, random_state=seed).split(gw_idx))
    if k == 1:
        draws = [[f] for f in families]
    else:
        draws = [sorted(np.random.default_rng(1000 * k + it).choice(families, size=k, replace=False).tolist())
                 for it in range(n_iter)]
    for it, held in enumerate(draws):
        held_mask = np.isin(fam_tr, held) & (y_tr == 1)
        rw_test = np.where(held_mask)[0]; rw_train = np.where((y_tr == 1) & ~held_mask)[0]
        for g, (tr_pos, te_pos) in enumerate(gw_folds):
            yield k, it, g, held, np.concatenate([gw_idx[tr_pos], rw_train]), np.concatenate([gw_idx[te_pos], rw_test])


def run_fold(view, view_name, k, it, gw_fold, held, train_idx, test_idx, models_and_seeds, val_size):
    X_fit, y_fit, _Xv, _yv, X_test, y_test, _n = _prepare_fold(
        view, view_name, "none", train_idx, test_idx, k=0, mfs_params={}, val_size=val_size, legacy_order=True
    )
    fam_test = view.fam_tr[test_idx]
    gw = y_test == 0
    rows = []
    for model_name, seed in models_and_seeds:
        clf = make_model(model_name, seed=seed)
        clf.fit(cast_for_model(X_fit, model_name), y_fit)
        Xt = cast_for_model(X_test, model_name)
        y_pred = clf.predict(Xt); scores = decision_scores(clf, Xt)
        per_fam = []
        for f in held:
            m = gw | (fam_test == f)
            per_fam.append(roc_auc_score(y_test[m], scores[m]))
        pooled = float(roc_auc_score(y_test, scores))
        rows.append({
            "k": k, "iter": it, "gw_fold": gw_fold, "held_families": "|".join(map(str, held)),
            "view": view_name, "model": model_name, "seed": seed, "n_test": int(len(y_test)),
            "n_rw_test": int((~gw).sum()), "mcc": float(matthews_corrcoef(y_test, y_pred)),
            "auroc": pooled, "pooled_auroc": pooled,
            "per_family_auroc_median": float(np.median(per_fam)), "per_family_auroc_min": float(np.min(per_fam)),
            "fpr": float(y_pred[gw].mean()), "recall": float(y_pred[~gw].mean()),
        })
    return rows


def summarize(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    m3 = pd.read_csv("results/m3_results.csv"); m3 = m3[m3["filter"] == "none"]
    m3m = m3.groupby(["view", "model"]).agg(m3_mcc=("mcc", "median"), m3_auroc=("auroc", "median"))
    # per-family AUROC and predict()-FPR on M3 from saved predictions (same definitions as LkFO rows)
    pr_all = pd.read_csv("results/m3_predictions.csv"); pr_all = pr_all[pr_all["filter"] == "none"]
    m3m["m3_fpr"] = pr_all.groupby(["view", "model", "seed"]).apply(lambda g: float(g[g.y_true == 0].y_pred.mean())).groupby(["view", "model"]).median()
    pr = pr_all[pr_all.seed == 0]
    pf = {}
    for (v, m), g in pr.groupby(["view", "model"]):
        gw = g[g.y_true == 0]; vals = []
        for f, gf in g[g.y_true == 1].groupby("family"):
            vals.append(roc_auc_score(np.r_[np.zeros(len(gw)), np.ones(len(gf))], np.r_[gw.score.values, gf.score.values]))
        pf[(v, m)] = float(np.median(vals))
    agg = df.groupby(["view", "model", "k"]).agg(mcc=("mcc", "median"), auroc=("pooled_auroc", "median"),
                                                  per_family_auroc=("per_family_auroc_median", "median"), fpr=("fpr", "median"),
                                                  n_folds=("mcc", "size")).reset_index()
    wide = agg.pivot(index=["view", "model"], columns="k", values=["mcc", "auroc", "per_family_auroc", "fpr"])
    wide.columns = [f"{a}_k{b}" for a, b in wide.columns]
    wide = wide.join(m3m); wide["m3_per_family_auroc"] = [pf.get(i, np.nan) for i in wide.index]
    for k in KS:
        wide[f"gap_mcc_k{k}_vs_m3"] = wide[f"mcc_k{k}"] - wide["m3_mcc"]
    wide = wide.reset_index()
    ResultsWriter.write_summary(wide.round(4), out_dir / "t1_lkfo_summary.csv")
    return wide


def plot(wide: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    views = ["header", "entropy", "imported_dll", "function_call"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, v in zip(axes, views):
        sub = wide[wide.view == v]
        for _, r in sub.iterrows():
            ys = [r[f"mcc_k{k}"] for k in KS]
            line, = ax.plot(KS, ys, marker="o", ms=4, label=model_label(r.model))
            ax.scatter([17.5], [r.m3_mcc], marker="*", s=90, color=line.get_color(), zorder=3)
        ax.set_xticks(list(KS) + [17.5]); ax.set_xticklabels([str(k) for k in KS] + ["holdout"])
        ax.set_title(view_label(v)); ax.set_xlabel("k held-out families (train-only)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("median MCC, no selection (stars: official holdout)"); axes[-1].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path); fig.savefig(path.with_suffix(".png"), dpi=150); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS))
    p.add_argument("--ks", nargs="+", type=int, default=list(KS))
    p.add_argument("--n-iter", type=int, default=20)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stage", choices=["run", "summarize", "plot", "all"], default="all",
                   help="'plot' (Phase 16 R3) redraws figures/fig7_lkfo_curve from the committed t1_lkfo_summary.csv only")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir = Path("results/p7"); out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    if a.stage in ("run", "all"):
        for v in a.views:
            view = ViewLoader().load(v)
            ms = [(m, s) for m in MODEL_NAMES for s in ([0] if (a.dry_run or m not in SEEDED_MODELS) else range(a.seeds))]
            rounds = [r for k in a.ks for r in lkfo_rounds(view.y_tr, view.fam_tr, k, 2 if a.dry_run else a.n_iter)]
            if a.dry_run:
                rounds = rounds[:2] + rounds[-2:]
            t0 = time.perf_counter(); logger.info("T1 %s: %d folds", v, len(rounds))
            res = Parallel(n_jobs=a.n_jobs)(delayed(run_fold)(view, v, k, it, g, held, tr, te, ms, a.val_size)
                                            for k, it, g, held, tr, te in rounds)
            df = pd.DataFrame([r for fr in res for r in fr]); frames.append(df)
            ResultsWriter.write_summary(df, out_dir / (f"t1_lkfo_{v}{'_dryrun' if a.dry_run else ''}.csv"))
            logger.info("  %s done in %.1f min; median MCC by k: %s", v, (time.perf_counter() - t0) / 60,
                        df.groupby("k").mcc.median().round(3).to_dict())
        if a.dry_run:
            return
        df = pd.concat(frames, ignore_index=True); ResultsWriter.write_summary(df, out_dir / "t1_lkfo.csv")
    if a.stage == "plot":
        plot(pd.read_csv(out_dir / "t1_lkfo_summary.csv"), Path("figures/fig7_lkfo_curve.pdf")); return
    if a.stage in ("summarize", "all"):
        if not frames:
            df = pd.concat([pd.read_csv(f) for f in sorted(out_dir.glob("t1_lkfo_*.csv")) if "summary" not in f.name and "dryrun" not in f.name], ignore_index=True)
        wide = summarize(df, out_dir); plot(wide, Path("figures/fig7_lkfo_curve.pdf"))
        cols = ["view", "model"] + [f"mcc_k{k}" for k in KS] + ["m3_mcc"] + [f"auroc_k{k}" for k in KS] + ["m3_auroc", "m3_per_family_auroc"]
        print(wide[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
