"""T23 — benign-only collection-batch test on the three opcode n-gram views (Phase 16, R8).

Why
---
The manuscript's four structural views all separate the two benign collection batches
(AUROC 0.92-0.96). The released 3-gram, 4-gram and 5-gram opcode views were left outside
the study because they are pre-selected to 1,000 columns by the dataset authors, which
rules out the fold-internal taxonomy and selector analyses. They can still answer one
protocol question: does the collection batch also show in opcode statistics of benign
files? If it does, the batch structure is not an artefact of PE-header/import extraction.

Pre-registered design (fixed before running)
--------------------------------------------
* Data: dataset/CSVs/Individual/{3gram,4gram,5gram}.csv read DIRECTLY (float64). The
  shared ``ViewLoader`` casts sparse views to int8, which is correct for the 0/1 import
  views but would clip n-gram counts (raw maximum 4,251,017; 10.6% of 3-gram cells exceed
  127). No published number used the n-gram views; the loader now refuses to cast such
  values (Phase 16 guard). Benign rows only, split by the official ID ranges:
  1134 training-batch vs 133 test-batch benign files.
* Preprocessing: log1p on counts, then MaxAbs (fitted inside each CV fold by the logistic
  pipeline; the forest is scale-invariant). Same estimators as T5 / Table 4
  (``effdim.audit.batch_estimator``: RF 300 trees balanced; L2 logistic C=1 balanced),
  StratifiedKFold(5, shuffle, seed 0), 2,000 label permutations from ``default_rng(0)``,
  p = (1 + #{null >= obs}) / 2001.
* Univariate: AUROC of every n-gram (oriented >= 0.5; invariant to log1p), top 10 per view.
* Prediction written down first: if opcode statistics carry the batch, AUROC will be well
  above the null maximum (~0.61 at 2,000 permutations); a value near 0.5 would mean the
  batch structure is confined to the PE-structure views.

Touches benign test rows (no detector, no family labels) -> registered post-hoc
``t23_ngram_batch``.

Outputs (results/p16/)
  t23_ngram_batch.csv          view, classifier, observed_auroc, n_perm, null_mean, null_sd, null_p95, null_max, p_perm
  t23_ngram_univariate.csv     view, rank, column, univariate_auroc, mean_log1p_train_batch, mean_log1p_test_batch

R9 additions: ``--normalise rowfreq`` replaces log1p counts by within-file relative frequencies
(row sum = 1; no log), which removes file size from the representation; if the batch AUROC stays
high the batch is in opcode COMPOSITION, if it collapses it was file SIZE. ``--probs-only`` fits
each view/classifier once (no permutations), asserts the AUROC reproduces the stored 2,000-
permutation run to 3 decimals, and saves the cross-validated probabilities
(t23_ngram_cv_probs.csv) so experiments/stats_bootstrap_intervals.py --stage opcode can attach bootstrap
intervals to the opcode rows of Table 4 without refitting.

Run
  .env/bin/python experiments/rq3_opcode_batch.py --estimate-only
  # each view separately so that every invocation stays under 4 h (RF ~69 min + LR ~24 min per view):
  for v in 3gram 4gram 5gram; do .env/bin/python experiments/rq3_opcode_batch.py --n-perm 2000 --n-jobs 10 --views $v --tag _$v; done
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MaxAbsScaler

from effdim import audit
from effdim.experiment import ResultsWriter
from effdim.load import TEST_GW_ID_RANGE, TRAIN_GW_ID_RANGE

logger = logging.getLogger(__name__)
VIEWS = ("3gram", "4gram", "5gram")
OUT = Path("results/p16")
META_COLS = ["ID", "filename", "RG", "family"]


def load_benign(view: str, normalise: str = "log1p"):
    """Benign rows of one n-gram view + batch label (0 train, 1 test).
    ``normalise``: 'log1p' (counts -> log1p, the pre-registered default) or 'rowfreq' (counts / row sum)."""
    df = pd.read_csv(f"dataset/CSVs/Individual/{view}.csv")
    ids = df["ID"].to_numpy()
    tr = (ids >= TRAIN_GW_ID_RANGE[0]) & (ids <= TRAIN_GW_ID_RANGE[1]) & (df["RG"].to_numpy() == 0)
    te = (ids >= TEST_GW_ID_RANGE[0]) & (ids <= TEST_GW_ID_RANGE[1]) & (df["RG"].to_numpy() == 0)
    assert tr.sum() == 1134 and te.sum() == 133, (tr.sum(), te.sum())
    X = np.log1p(df.loc[tr | te, df.columns.difference(META_COLS, sort=False)].to_numpy(dtype=np.float64))
    cols = np.array([c for c in df.columns if c not in META_COLS])
    b = np.r_[np.zeros(int(tr.sum())), np.ones(int(te.sum()))].astype(int)
    # rows are ordered train-batch first, then test-batch, by construction of the mask ordering
    order = np.r_[np.flatnonzero(tr), np.flatnonzero(te)]
    raw = df.loc[:, cols].to_numpy(dtype=np.float64)[order]
    if normalise == "log1p":
        X = np.log1p(raw)
    elif normalise == "rowfreq":
        X = raw / np.clip(raw.sum(1, keepdims=True), 1, None)
    else:
        raise ValueError(normalise)
    return X, b, cols


def univariate(X, b, cols, k=10) -> pd.DataFrame:
    rows = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.max() == col.min():
            continue
        a = roc_auc_score(b, col)
        rows.append({"column": cols[j], "univariate_auroc": max(a, 1 - a), "mean_log1p_train_batch": float(col[b == 0].mean()),
                     "mean_log1p_test_batch": float(col[b == 1].mean())})
    d = pd.DataFrame(rows).sort_values("univariate_auroc", ascending=False).head(k).reset_index(drop=True)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    return d


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-perm", type=int, default=2000); p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--views", nargs="+", default=list(VIEWS), choices=list(VIEWS))
    p.add_argument("--tag", default="", help="suffix when the views are run in separate invocations (each < 4 h)")
    p.add_argument("--estimate-only", action="store_true")
    p.add_argument("--normalise", choices=["log1p", "rowfreq"], default="log1p")
    p.add_argument("--probs-only", action="store_true", help="R9: one CV fit per view/classifier, save probabilities, no permutations")
    a = p.parse_args(argv); OUT.mkdir(parents=True, exist_ok=True)

    data = {v: load_benign(v, a.normalise) for v in a.views}
    if a.probs_only:
        from effdim.posthoc import record
        prows = []
        for v in a.views:
            X, b, _ = data[v]; Xs = MaxAbsScaler().fit_transform(X)
            res, probs = audit.benign_batch_separability(Xs, b, n_perm=0, seed=0, return_probs=True)
            ref = pd.read_csv(OUT / f"t23_ngram_batch_{v}.csv").set_index("classifier").observed_auroc
            for clf, pr in probs.items():
                obs = float(res.set_index("classifier").loc[clf, "observed_auroc"])
                assert abs(obs - float(ref[clf])) < 5e-4, (v, clf, obs, float(ref[clf]))
                prows += [{"view": v, "classifier": clf, "row": i, "y_batch": int(yy), "p": float(pp)} for i, (yy, pp) in enumerate(zip(b, pr))]
                logger.info("  %s %s: AUROC %.4f reproduces the stored run", v, clf, obs)
        ResultsWriter.write_summary(pd.DataFrame(prows), OUT / "t23_ngram_cv_probs.csv")
        record(name="t23_ngram_batch", purpose="Recover the cross-validated probabilities of the T23 opcode batch test (one fit per "
               "view/classifier, identical estimator and folds; AUROC asserted to reproduce the 2,000-permutation run) so bootstrap "
               "intervals can be attached without refitting. Benign rows only.",
               config_used={"views": a.views, "normalise": a.normalise, "n_perm": 0}, outputs=[str(OUT / "t23_ngram_cv_probs.csv")], notes="Phase 16 R9.")
        return
    if a.estimate_only:
        X, b, _ = data[a.views[0]]; Xs = MaxAbsScaler().fit_transform(X)
        total = 0.0
        for name in ("rf", "logreg"):
            perms = [np.random.default_rng(0).permutation(b) for _ in range(a.n_jobs)]
            t0 = time.perf_counter()
            Parallel(n_jobs=a.n_jobs)(delayed(audit._cv_probs)(name, Xs, pm, 0) for pm in perms)
            dt = time.perf_counter() - t0; cell = dt * a.n_perm / a.n_jobs; total += cell
            logger.info("  %s: %d permuted fits on %d jobs %.1fs -> %d perms ~ %.1f min per view", name, a.n_jobs, a.n_jobs, dt, a.n_perm, cell / 60)
        logger.info("ESTIMATE: %.2f h for 3 views x 2 classifiers (+15%%)", total * 3 * 1.15 / 3600)
        return

    rows, draws, uni = [], [], []
    for v in a.views:
        X, b, cols = data[v]
        Xs = MaxAbsScaler().fit_transform(X)          # global MaxAbs on log1p; the logistic pipeline re-fits its own per fold
        t0 = time.perf_counter()
        res, probs = audit.benign_batch_separability(Xs, b, n_perm=a.n_perm, seed=0, n_jobs=a.n_jobs, return_probs=True)
        for _, r in res.iterrows():
            rows.append({"view": v, **r.to_dict()})
        # re-draw the null for the draws file (same RNG -> identical permutations) is expensive; store summary only
        u = univariate(X, b, cols); u.insert(0, "view", v); uni.append(u)
        logger.info("%s done in %.1f min: %s", v, (time.perf_counter() - t0) / 60, res[["classifier", "observed_auroc", "null_max", "p_perm"]].round(4).to_dict("records"))
    out = pd.DataFrame(rows); ResultsWriter.write_summary(out, OUT / f"t23_ngram_batch{a.tag}.csv")
    ResultsWriter.write_summary(pd.concat(uni, ignore_index=True), OUT / f"t23_ngram_univariate{a.tag}.csv")
    from effdim.posthoc import record
    record(name="t23_ngram_batch",
           purpose="Benign-only collection-batch test (T5 protocol: RF 300 balanced / MaxAbs + L2 logistic, 5-fold, label "
                   "permutations) on the three pre-selected opcode n-gram views, read directly from the CSVs as float64 log1p "
                   "counts. Benign rows only; no detector; no family labels.",
           config_used={"views": a.views, "classifiers": ["rf", "logreg"], "preprocessing": f"{a.normalise} -> MaxAbs", "n_perm": a.n_perm,
                        "estimator": "effdim.audit.batch_estimator", "loader": "direct CSV (ViewLoader int8 cast unsafe for counts)"},
           outputs=[str(OUT / f"t23_ngram_batch{a.tag}.csv"), str(OUT / f"t23_ngram_univariate{a.tag}.csv")], notes="Phase 16 R8.")
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False)); print(pd.concat(uni).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
