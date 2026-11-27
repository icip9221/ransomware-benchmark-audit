"""E-8 — does the benign-only batch-separability test reproduce on a second corpus?

The paper's central claim rests on a measurement made on one dataset: benign
samples alone, which carry no family label, separate the Moreira 2021 and 2022
collection builds at AUROC 0.92-0.96 against a permutation null of 0.50
(Section 5.4), and still separate at 0.93-0.95 after every artifact column we
could name is removed (T9). If that is a property of malware benchmarks rather
than of one benchmark, the reporting protocol we propose is worth something
beyond this dataset; if it is not, the protocol is still the instrument that
told the two cases apart.

This script runs the same test on BODMAS (Yang et al., 2021), chosen because it
is the only open corpus with per-sample timestamps, family labels, and a benign
half large enough to split temporally. See the BODMAS exploratory analysis for what the
corpus contains and why these windows.

**The design difference that matters.** BODMAS ships EMBER feature vectors, not
the five structural views, and EMBER's `HeaderFileInfo` block carries the raw PE
compile timestamp at dim 626 (verified: median 1.39e9, max exactly the
0xFFFFFFFF sentinel). Left in the matrix, "which window is this sample from" is
answerable by reading a clock and a high AUROC would say nothing about toolchain
provenance. The three column sets below exist to separate that from the real
signal; `minus_time` is the primary number, not `full`.

Pilot, disclosed (this is an adaptive look and the paper's own standard is to
register such things rather than present the design as fixed blind): before
settling the design we timed one 5-fold fit and saw the full-window RF AUROC at
0.912, and at subsampled sizes 0.836 (n = 4 000) and 0.793 (n = 2 400). Two
things follow and both changed the design. A single 5-fold fit on the full
35 763 benign takes ~105 s, so 200 permutations per cell would cost ~46 h; and
**the statistic scales with n**, so quoting the full-window 0.912 against
Moreira's 0.92-0.96 -- measured on 1 267 benign -- would be comparing a larger
training set, not a stronger artifact. Both numbers are therefore reported.

Pre-registration (fixed after that pilot, before the registered run):

  Windows        A = 2019-08-01 .. 2019-11-30 (n = 14 477 benign)
                 B = 2020-06-01 .. 2020-09-30 (n = 21 286 benign)
                 six-month gap 2019-12 .. 2020-05 discarded, so the contrast is
                 a roughly one-year separation as in the Moreira builds rather
                 than two adjacent months.
  Samples        benign only -- no malware row, no family, no detector label, so
                 separability cannot be explained by novelty.
  Sample sizes   full_n     every benign sample in the two windows; the largest
                            effect BODMAS can show, no permutation null (cost).
                 matched_n  634 per window = 1 268 total, matching the 1 267 of
                            the Moreira test, so the two AUROCs are comparable.
                            10 independent subsamples for the point estimate;
                            the permutation null runs on the first of them.
  Column sets    full        all 2381 EMBER features
                 minus_time  drop dim 626 (coff.timestamp) and the explicit
                             version fields in TIME_DIMS  <- PRIMARY
                 minus_time_minus_top20
                             additionally drop the 20 columns with the highest
                             univariate batch AUROC (the T9 analogue: does
                             removing what we can name remove the confounder?)
  Models         RF(300, class_weight=balanced) and L2 logistic regression on
                 MaxAbs-scaled input -- identical to P6.1b/T5/T9.
  Protocol       5-fold StratifiedKFold, AUROC of cross_val_predict
                 probabilities, 200 label permutations at matched_n.
  Robustness     the same contrast on adjacent windows (2019-11 vs 2019-12, no
                 gap) to show whether the effect is abrupt or grows with the
                 temporal distance.
  Reported       AUROC per (contrast x sample size x column set x model), the
                 permutation p, and the above-chance scale (AUROC - 0.5) so the
                 magnitude is directly comparable with the Moreira numbers.

No model or parameter choice anywhere else in the study depends on this script's
output, and it touches no file under `results/` belonging to the first corpus.

Outputs: results/p10/e8_bodmas_batch.csv        (one row per contrast x set x model)
         results/p10/e8_bodmas_batch_null.csv   (permutation nulls)
         results/p10/e8_bodmas_topcols.csv      (the 20 dropped columns, named)
"""
from __future__ import annotations

import argparse
import logging
import time
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from joblib import Parallel, delayed
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MaxAbsScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

SEED = 20260916
N_PERM = 200
N_FOLDS = 5
N_TOP = 20
MATCHED_PER_WINDOW = 634   # 1 268 total, matching the 1 267 benign of the Moreira test
N_SUBSAMPLES = 10

# EMBER 2381-d layout, verified against the data in the BODMAS exploratory analysis.
BLOCKS = {
    "ByteHistogram": (0, 256), "ByteEntropy": (256, 512), "Strings": (512, 616),
    "General": (616, 626), "Header": (626, 688), "Section": (688, 943),
    "Imports": (943, 2223), "Exports": (2223, 2351), "DataDirs": (2351, 2381),
}

# dim 626 is coff.timestamp. The header block also carries image/linker/subsystem
# version numbers, which encode build epoch almost as directly; EMBER orders the
# optional-header scalars after three 10-wide hashed groups (subsystem,
# dll_characteristics, magic), i.e. from 626+21+30 = 677.
TIME_DIMS = [626] + list(range(677, 685))

CONTRASTS = {
    "gap_1y": (("2019-08-01", "2019-12-01"), ("2020-06-01", "2020-10-01")),
    "adjacent": (("2019-11-01", "2019-12-01"), ("2019-12-01", "2020-01-01")),
}


def load(npz: Path, meta: Path):
    d = np.load(npz)
    X, y = d["X"], d["y"]
    m = pd.read_csv(meta)
    # tz-aware Timestamps come back as object dtype and will not compare against
    # np.datetime64; drop the (uniform, UTC) offset so the windows are plain datetime64.
    ts = pd.to_datetime(m["timestamp"], utc=True, errors="coerce").dt.tz_localize(None)
    benign = (y == 0) & ts.notna().to_numpy()
    logger.info("loaded %d samples, %d benign with a usable timestamp", len(y), benign.sum())
    return X, ts.to_numpy(), benign


def window_mask(ts, benign, lo, hi):
    return benign & (ts >= np.datetime64(lo)) & (ts < np.datetime64(hi))


def make_model(name, n_jobs=-1):
    """``n_jobs`` only sets RF threading (Phase 16: 1 inside parallel permutation workers);
    it never changes the fitted model, which is fixed by ``random_state=SEED``."""
    est = (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=SEED, n_jobs=n_jobs)
           if name == "rf" else
           LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))
    return Pipeline([("scale", MaxAbsScaler()), ("clf", est)])


def batch_auroc(X, y, name, n_jobs=-1):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    p = cross_val_predict(make_model(name, n_jobs), X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(roc_auc_score(y, p))


def univariate_top(X, y, k):
    """Columns with the highest single-column batch AUROC (used only to drop them)."""
    scores = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.max() == col.min():
            scores.append(0.5)
            continue
        a = roc_auc_score(y, col)
        scores.append(max(a, 1 - a))
    s = np.asarray(scores)
    return np.argsort(-s)[:k], s


def block_of(dim):
    for name, (a, b) in BLOCKS.items():
        if a <= dim < b:
            return name
    return "?"


def _subsample(idxA, idxB, n, rng):
    a = rng.choice(idxA, min(n, len(idxA)), replace=False)
    b = rng.choice(idxB, min(n, len(idxB)), replace=False)
    return np.concatenate([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=Path("dataset/bodmas/bodmas.npz"))
    p.add_argument("--meta", type=Path, default=Path("dataset/bodmas/bodmas_metadata.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p10"))
    p.add_argument("--n-perm", type=int, default=N_PERM)
    p.add_argument("--skip-full-n", action="store_true",
                   help="skip the full-window point estimates (~20 min) and run matched_n only")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Phase 16: parallel workers for the permutation null (default 1 = the original "
                        "sequential loop). Permutations are pre-drawn from the same RNG in the same order, "
                        "so results are identical for any value.")
    p.add_argument("--estimate-only", action="store_true",
                   help="Phase 16: time one permuted fit per null cell, print the projected wall time, exit")
    args = p.parse_args(argv)

    X, ts, benign = load(args.npz, args.meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, nulls, dropped_rows, est_total = [], [], [], []
    for cname, ((a0, a1), (b0, b1)) in CONTRASTS.items():
        mA = window_mask(ts, benign, a0, a1)
        mB = window_mask(ts, benign, b0, b1)
        idxA, idxB = np.where(mA)[0], np.where(mB)[0]
        logger.info("%s: window A n=%d, window B n=%d", cname, len(idxA), len(idxB))

        # Column selection is fixed once per contrast on the full window pair, so
        # every subsample sees the same three matrices.
        allidx = np.concatenate([idxA, idxB])
        yall = np.r_[np.zeros(len(idxA)), np.ones(len(idxB))].astype(int)
        top_idx, _ = univariate_top(X[allidx], yall, N_TOP)
        if cname == "gap_1y":
            for r, j in enumerate(top_idx):
                dropped_rows.append({"rank": r + 1, "dim": int(j), "block": block_of(int(j))})

        sets = {
            "full": np.arange(X.shape[1]),
            "minus_time": np.setdiff1d(np.arange(X.shape[1]), TIME_DIMS),
            "minus_time_minus_top20": np.setdiff1d(
                np.arange(X.shape[1]), np.union1d(TIME_DIMS, top_idx)),
        }

        # ---- full_n point estimates (no null: one fit is ~105 s) ----
        if not args.skip_full_n:
            for sname, cols in sets.items():
                for mdl in ("rf", "logreg"):
                    auc = batch_auroc(X[np.ix_(allidx, cols)], yall, mdl)
                    rows.append({"contrast": cname, "sample_size": "full_n",
                                 "column_set": sname, "model": mdl, "n_cols": len(cols),
                                 "n_A": len(idxA), "n_B": len(idxB), "n_draws": 1,
                                 "auroc_mean": auc, "auroc_sd": 0.0,
                                 "above_chance": auc - 0.5})
                    logger.info("  full_n   %-24s %-6s AUROC=%.4f", sname, mdl, auc)

        # ---- matched_n: 10 subsamples, plus a permutation null on the first ----
        for sname, cols in sets.items():
            for mdl in ("rf", "logreg"):
                aucs = []
                for r in range(0 if args.estimate_only else N_SUBSAMPLES):
                    rng = np.random.default_rng(SEED + r)
                    sub, ysub = _subsample(idxA, idxB, MATCHED_PER_WINDOW, rng)
                    aucs.append(batch_auroc(X[np.ix_(sub, cols)], ysub, mdl))
                aucs = np.asarray(aucs)
                if len(aucs):
                    rows.append({"contrast": cname, "sample_size": "matched_n",
                                 "column_set": sname, "model": mdl, "n_cols": len(cols),
                                 "n_A": MATCHED_PER_WINDOW, "n_B": MATCHED_PER_WINDOW,
                                 "n_draws": N_SUBSAMPLES,
                                 "auroc_mean": float(aucs.mean()), "auroc_sd": float(aucs.std()),
                                 "above_chance": float(aucs.mean()) - 0.5})
                    logger.info("  matched_n %-24s %-6s AUROC=%.4f +/- %.4f",
                                sname, mdl, aucs.mean(), aucs.std())

                if sname == "full" or cname != "gap_1y":
                    continue  # nulls only where the claim is made
                rng = np.random.default_rng(SEED)
                sub, ysub = _subsample(idxA, idxB, MATCHED_PER_WINDOW, rng)
                Xs = X[np.ix_(sub, cols)]
                pr = np.random.default_rng(SEED)
                if args.estimate_only:
                    t0 = time.perf_counter(); batch_auroc(Xs, pr.permutation(ysub), mdl, 1 if args.n_jobs > 1 else -1)
                    dt = time.perf_counter() - t0; est = dt * args.n_perm / max(args.n_jobs, 1)
                    est_total.append(est)
                    logger.info("  ESTIMATE %-24s %-6s one permuted fit %.1fs -> %d perms / %d jobs ~ %.1f min",
                                sname, mdl, dt, args.n_perm, args.n_jobs, est / 60)
                    continue
                obs = batch_auroc(Xs, ysub, mdl)
                perms = [pr.permutation(ysub) for _ in range(args.n_perm)]
                if args.n_jobs > 1:
                    draws = np.asarray(Parallel(n_jobs=args.n_jobs)(
                        delayed(batch_auroc)(Xs, pm, mdl, 1) for pm in perms))
                else:
                    draws = np.asarray([batch_auroc(Xs, pm, mdl) for pm in perms])
                pv = (1 + int((draws >= obs).sum())) / (1 + len(draws))
                nulls.append({"contrast": cname, "column_set": sname, "model": mdl,
                              "observed_auroc": obs, "n_perm": len(draws),
                              "null_mean": float(draws.mean()), "null_sd": float(draws.std()),
                              "null_max": float(draws.max()), "p_perm": pv})
                logger.info("  null      %-24s %-6s obs=%.4f null_max=%.4f p=%.4f",
                            sname, mdl, obs, draws.max(), pv)

    if args.estimate_only:
        logger.info("ESTIMATE: %.2f h wall for the %d null cells (+15%% overhead); nothing written",
                    sum(est_total) * 1.15 / 3600, len(est_total))
        return
    pd.DataFrame(rows).to_csv(args.out_dir / "e8_bodmas_batch.csv", index=False)
    pd.DataFrame(nulls).to_csv(args.out_dir / "e8_bodmas_batch_null.csv", index=False)
    pd.DataFrame(dropped_rows).to_csv(args.out_dir / "e8_bodmas_topcols.csv", index=False)
    logger.info("wrote 3 files to %s", args.out_dir)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
