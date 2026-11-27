"""T13 — isolating "pooling many novel families" from "fewer training families" (Phase 8; second-audit A3).

T1 reports that leave-15-families-out reproduces ~58% of the LOFO-to-holdout MCC
gap. That figure is the **median over 20 cells of a ratio**
``(mcc_k1 - mcc_k15) / (mcc_k1 - m3_mcc)`` whose denominator is small or negative
in some cells (header+rf: -0.019, giving a ratio of -7.31); the per-cell values
span -7.31 to +2.72, five exceed 1, two are negative, and the *ratio of medians*
is 0.70 rather than 0.58. The k-curve is also non-monotone: median recovery at
k = 5 is **-0.154**, i.e. MCC rises from k = 1 to k = 5. A headline that moves
between 0.58 and 0.70 depending on the order of median and division is not a
decomposition.

Two confounds are stacked in the T1 contrast: at k = 15 only 10 training families
remain (M3 trains on 25), and the positive rate in a k = 15 fold approaches M3's.
This script separates them with two legs that each hold one thing fixed.

**Leg A — pooling, with training fixed.** Draw 10 training families; fit ONE model
on those 10 plus 4/5 of goodware, choose ONE threshold on the fold's internal
85/15 split, then evaluate *that same fitted model at that same threshold* on the
goodware fold together with (i) each of the 15 held-out families alone and
(ii) all 15 pooled. Training set, model, threshold and goodware are identical
across the two evaluations, so the difference is the pooling/aggregation effect
and nothing else. AUROC is the clean read-out here because the per-family and
pooled evaluation sets have different class priors; the MCC difference is
reported too but is partly prior-driven.

**Leg B — training diversity, with the evaluated family fixed.** Take one held-out
family and score it under a model trained on 24 families (ordinary LOFO) versus
one trained on the same 10 families as Leg A. Same evaluated rows, same goodware
fold; the difference is the effect of training-family count alone.

Train-only: X_te is never read. Output: results/p8/t13_pooling_isolation.csv,
results/p8/t13_pooling_summary.csv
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
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import KFold

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.metrics import decision_scores
from effdim.models import MODEL_NAMES, cast_for_model, make_model
from experiments.pipeline_lofo_m1 import _prepare_fold

logger = logging.getLogger(__name__)

N_TRAIN_FAMS = 10          # so that 15 are held out, matching the 15 test families of M3
N_HELD_FAMS = 15
ITER_SEED_BASE = 7000


def _fit_and_score(view, view_name, train_idx, test_idx, model, seed, val_size):
    X_fit, y_fit, _Xv, _yv, X_test, y_test, _n = _prepare_fold(
        view, view_name, "none", train_idx, test_idx, k=0, mfs_params={},
        val_size=val_size, legacy_order=True,
    )
    clf = make_model(model, seed=seed)
    clf.fit(cast_for_model(X_fit, model), y_fit)
    Xt = cast_for_model(X_test, model)
    return y_test, clf.predict(Xt), decision_scores(clf, Xt)


def run(views: list[str], n_iter: int, seed: int, val_size: float, n_gw_folds: int) -> pd.DataFrame:
    rows: list[dict] = []
    for view_name in views:
        view = ViewLoader().load(view_name)
        y, fam = view.y_tr, view.fam_tr
        families = sorted(np.unique(fam[y == 1]).tolist())
        gw_idx = np.where(y == 0)[0]
        gw_folds = list(KFold(n_gw_folds, shuffle=True, random_state=seed).split(gw_idx))
        t0 = time.perf_counter()

        for it in range(n_iter):
            rng = np.random.default_rng(ITER_SEED_BASE + it)
            held = sorted(rng.choice(families, N_HELD_FAMS, replace=False).tolist())
            train_fams = [f for f in families if f not in held]
            gw_tr, gw_te = gw_idx[gw_folds[it % n_gw_folds][0]], gw_idx[gw_folds[it % n_gw_folds][1]]

            # ---- Leg A: one model on 10 families, evaluated pooled vs per-family ----
            tr_idx = np.r_[gw_tr, np.where(np.isin(fam, train_fams) & (y == 1))[0]]
            te_idx = np.r_[gw_te, np.where(np.isin(fam, held) & (y == 1))[0]]
            fam_te = fam[te_idx]
            for model in MODEL_NAMES:
                y_test, y_pred, scores = _fit_and_score(
                    view, view_name, tr_idx, te_idx, model, 0, val_size
                )
                gw_mask = y_test == 0
                per_mcc, per_auc = [], []
                for f in held:
                    m = gw_mask | (fam_te == f)
                    per_mcc.append(float(matthews_corrcoef(y_test[m], y_pred[m])))
                    per_auc.append(float(roc_auc_score(y_test[m], scores[m])))
                rows.append({
                    "leg": "A_pooling", "view": view_name, "iter": it, "model": model,
                    "n_train_fams": len(train_fams), "n_held_fams": len(held),
                    "pooled_mcc": float(matthews_corrcoef(y_test, y_pred)),
                    "pooled_auroc": float(roc_auc_score(y_test, scores)),
                    "perfam_mcc_median": float(np.median(per_mcc)),
                    "perfam_auroc_median": float(np.median(per_auc)),
                    "perfam_auroc_min": float(np.min(per_auc)),
                })

            # ---- Leg B: one held family, 24 vs 10 training families ----
            f1 = held[0]
            te1 = np.r_[gw_te, np.where((fam == f1) & (y == 1))[0]]
            for regime, tf in (("train10", train_fams), ("train24", [f for f in families if f != f1])):
                tri = np.r_[gw_tr, np.where(np.isin(fam, tf) & (y == 1))[0]]
                for model in MODEL_NAMES:
                    y_test, y_pred, scores = _fit_and_score(
                        view, view_name, tri, te1, model, 0, val_size
                    )
                    rows.append({
                        "leg": "B_traindiv", "view": view_name, "iter": it, "model": model,
                        "regime": regime, "n_train_fams": len(tf), "held_family": int(f1),
                        "mcc": float(matthews_corrcoef(y_test, y_pred)),
                        "auroc": float(roc_auc_score(y_test, scores)),
                    })
        logger.info("  %s done in %.1f min", view_name, (time.perf_counter() - t0) / 60)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, m3_predictions: Path) -> pd.DataFrame:
    a = df[df.leg == "A_pooling"].copy()
    a["d_auroc"] = a.perfam_auroc_median - a.pooled_auroc
    a["d_mcc"] = a.perfam_mcc_median - a.pooled_mcc
    b = df[df.leg == "B_traindiv"]
    piv = b.pivot_table(index=["view", "model", "iter"], columns="regime", values=["mcc", "auroc"])
    piv.columns = [f"{m}_{r}" for m, r in piv.columns]
    piv = piv.assign(d_auroc=piv.auroc_train10 - piv.auroc_train24,
                     d_mcc=piv.mcc_train10 - piv.mcc_train24)

    rows = [
        {"quantity": "Leg A: per-family minus pooled AUROC (training fixed at 10 families)",
         "median": float(a.d_auroc.median()), "n": int(len(a))},
        {"quantity": "Leg A: per-family minus pooled MCC (prior-confounded, for reference)",
         "median": float(a.d_mcc.median()), "n": int(len(a))},
        {"quantity": "Leg B: AUROC with 10 training families minus 24 (same held family)",
         "median": float(piv.d_auroc.median()), "n": int(len(piv))},
        {"quantity": "Leg B: MCC with 10 training families minus 24 (same held family)",
         "median": float(piv.d_mcc.median()), "n": int(len(piv))},
    ]

    if m3_predictions.exists():
        pr = pd.read_csv(m3_predictions)
        pr = pr[(pr["filter"] == "none") & (pr["seed"] == 0)]
        pooled, perfam = [], []
        for (_v, _m), g in pr.groupby(["view", "model"]):
            gw = g[g.y_true == 0]
            pooled.append(roc_auc_score(g.y_true, g.score))
            perfam.append(np.median([
                roc_auc_score(np.r_[np.zeros(len(gw)), np.ones(len(gf))],
                              np.r_[gw.score.to_numpy(), gf.score.to_numpy()])
                for _f, gf in g[g.y_true == 1].groupby("family")
            ]))
        # Paired: the median of the per-configuration differences, NOT the difference
        # of the two medians. The unpaired form overstates this gap by 0.030 (0.0804
        # against 0.0502) and is the same median-of-X vs X-of-medians defect this
        # script was written to remove from the k=15 ratio; see t15 and Appendix C.3.
        holdout_gap = float(np.median(np.asarray(perfam) - np.asarray(pooled)))
        rows.append({"quantity": "Holdout: per-family minus pooled AUROC (the quantity to decompose)",
                     "median": holdout_gap, "n": int(len(pooled))})
        rows.append({"quantity": "Holdout gap, unpaired (difference of medians) — superseded, kept for traceability",
                     "median": float(np.median(perfam) - np.median(pooled)), "n": int(len(pooled))})
        rows.append({"quantity": "Share of the holdout gap attributable to pooling alone",
                     "median": float(a.d_auroc.median() / holdout_gap) if holdout_gap else float("nan"),
                     "n": int(len(a))})
    return pd.DataFrame(rows)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS))
    p.add_argument("--n-iter", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--n-gw-folds", type=int, default=5)
    p.add_argument("--m3-predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p8"))
    p.add_argument("--dry-run", action="store_true", help="2 views, 2 iterations, separate output dir")
    a = p.parse_args(argv)

    views = a.views[:2] if a.dry_run else a.views
    n_iter = 2 if a.dry_run else a.n_iter
    df = run(views, n_iter, a.seed, a.val_size, a.n_gw_folds)
    summary = summarize(df, a.m3_predictions)

    out_dir = (a.out_dir / "dryrun") if a.dry_run else a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ResultsWriter.write_summary(df.round(6), out_dir / "t13_pooling_isolation.csv")
    ResultsWriter.write_summary(summary.round(6), out_dir / "t13_pooling_summary.csv")

    pd.set_option("display.width", 220)
    print(summary.round(4).to_string(index=False))
    A = df[df.leg == "A_pooling"]
    print("\nLeg A by view (median over iterations x models):")
    print(A.groupby("view").agg(pooled_auroc=("pooled_auroc", "median"),
                                perfam_auroc=("perfam_auroc_median", "median"),
                                pooled_mcc=("pooled_mcc", "median"),
                                perfam_mcc=("perfam_mcc_median", "median")).round(4).to_string())


if __name__ == "__main__":
    main()
