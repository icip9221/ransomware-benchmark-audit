"""T28 — BODMAS benign-only batch test at the primary benchmark's group sizes (Phase 17, review M11).

Why
---
The manuscript compares BODMAS's matched-size batch AUROC (0.681 in E8, 0.659 in the
E9 family/time windows) with the primary benchmark's 0.92-0.96 and calls the BODMAS
runs "matched size". They match the TOTAL (634 + 634 = 1,268 vs 1,134 + 133 = 1,267),
not the group sizes: the primary test batch has only 133 benign files. AUROC is
prevalence-invariant, but what a cross-validated classifier can learn is not
(peer review, Major Comment 11). This script reruns the BODMAS test with exactly
1,134 earlier-window and 133 later-window benign files, and the reverse.

Pre-registered design (fixed before the first run)
--------------------------------------------------
* Estimator, folds, column sets and loading are IMPORTED from
  experiments/rq6_bodmas_benign_batch.py (``load``, ``window_mask``, ``batch_auroc``,
  ``TIME_DIMS``, ``CONTRASTS``, ``SEED``): RF(300, balanced) / MaxAbs + L2 logistic
  regression, StratifiedKFold(5, shuffle, SEED), AUROC of cross_val_predict.
* Contrasts:
    e8_gap_1y        E8's primary windows (2019-08..11 vs 2020-06..09);
    e9_family_time   E9's benign windows (2019-08..12 vs 2020-03..09), drawn here from
                     the whole windows, not from E9's 8,000-per-side caps.
* Allocations (earlier window, later window):
    moreira  (1134, 133)  the primary benchmark's benign train / test batch sizes;
    reversed (133, 1134);
    balanced (634, 634)   reference, the existing "matched size" design.
* Column sets: minus_time (primary, 2,372 columns) and full (2,381).
* Ten subsamples per cell, ``default_rng(SEED + r)`` as in E8; mean and SD reported.
* Permutation null: 200 label permutations on the first subsample of every
  minus_time cell with an unbalanced allocation (``default_rng(SEED)`` as in E8);
  p = (1 + #{null >= obs}) / 201.
* Touches no file of the Moreira corpus; no test-access registration.
* Prediction written down before running: the unbalanced allocations give AUROCs
  within a few hundredths of the balanced ones, i.e. the 0.66-0.68 vs 0.92-0.96
  contrast survives exact group-size matching.

Outputs (results/p17/)
  t28_bodmas_unbalanced.csv        contrast, allocation, column_set, model, n_A, n_B, auroc_mean, auroc_sd
  t28_bodmas_unbalanced_null.csv   contrast, allocation, model, observed, null_mean, null_max, p_perm

Run
  .env/bin/python experiments/rq6_bodmas_group_sizes.py --n-perm 200 --n-jobs 10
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
from joblib import Parallel, delayed

from effdim.experiment import ResultsWriter
from experiments.rq6_bodmas_benign_batch import CONTRASTS, SEED, TIME_DIMS, batch_auroc, load, window_mask

logger = logging.getLogger(__name__)

N_SUBSAMPLES = 10
OUT_DIR = Path("results/p17")
WINDOWS = {
    "e8_gap_1y": CONTRASTS["gap_1y"],
    "e9_family_time": (("2019-08-01", "2020-01-01"), ("2020-03-01", "2020-10-01")),
}
ALLOCATIONS = {"moreira": (1134, 133), "reversed": (133, 1134), "balanced": (634, 634)}


def subsample(idxA, idxB, nA, nB, rng):
    a = rng.choice(idxA, nA, replace=False)
    b = rng.choice(idxB, nB, replace=False)
    return np.concatenate([a, b]), np.r_[np.zeros(nA), np.ones(nB)].astype(int)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", type=Path, default=Path("dataset/bodmas/bodmas.npz"))
    p.add_argument("--meta", type=Path, default=Path("dataset/bodmas/bodmas_metadata.csv"))
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)

    X, ts, benign = load(args.npz, args.meta)
    sets = {"minus_time": np.setdiff1d(np.arange(X.shape[1]), TIME_DIMS), "full": np.arange(X.shape[1])}

    rows, nulls = [], []
    for cname, ((a0, a1), (b0, b1)) in WINDOWS.items():
        idxA = np.where(window_mask(ts, benign, a0, a1))[0]
        idxB = np.where(window_mask(ts, benign, b0, b1))[0]
        logger.info("%s: earlier window n=%d, later window n=%d", cname, len(idxA), len(idxB))
        for alloc, (nA, nB) in ALLOCATIONS.items():
            for sname, cols in sets.items():
                for mdl in ("rf", "logreg"):
                    aucs = []
                    for r in range(N_SUBSAMPLES):
                        sub, ysub = subsample(idxA, idxB, nA, nB, np.random.default_rng(SEED + r))
                        aucs.append(batch_auroc(X[np.ix_(sub, cols)], ysub, mdl, n_jobs=-1))
                    aucs = np.asarray(aucs)
                    rows.append({"contrast": cname, "allocation": alloc, "column_set": sname, "model": mdl,
                                 "n_A": nA, "n_B": nB, "n_draws": len(aucs),
                                 "auroc_mean": float(aucs.mean()), "auroc_sd": float(aucs.std())})
                    logger.info("  %-14s %-8s %-10s %-6s AUROC %.4f +/- %.4f", cname, alloc, sname, mdl,
                                aucs.mean(), aucs.std())
                    if sname != "minus_time" or alloc == "balanced" or args.n_perm == 0:
                        continue
                    sub, ysub = subsample(idxA, idxB, nA, nB, np.random.default_rng(SEED))
                    Xs = X[np.ix_(sub, cols)]
                    obs = batch_auroc(Xs, ysub, mdl, n_jobs=-1)
                    pr = np.random.default_rng(SEED)
                    perms = [pr.permutation(ysub) for _ in range(args.n_perm)]
                    draws = np.asarray(Parallel(n_jobs=args.n_jobs)(
                        delayed(batch_auroc)(Xs, pm, mdl, 1) for pm in perms))
                    pv = (1 + int((draws >= obs).sum())) / (1 + len(draws))
                    nulls.append({"contrast": cname, "allocation": alloc, "model": mdl, "observed": obs,
                                  "n_perm": len(draws), "null_mean": float(draws.mean()),
                                  "null_max": float(draws.max()), "p_perm": pv})
                    logger.info("    null obs=%.4f null_max=%.4f p=%.4f", obs, draws.max(), pv)

    ResultsWriter.write_summary(pd.DataFrame(rows), args.out_dir / "t28_bodmas_unbalanced.csv")
    if nulls:
        ResultsWriter.write_summary(pd.DataFrame(nulls), args.out_dir / "t28_bodmas_unbalanced_null.csv")
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        print(pd.DataFrame(nulls).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
