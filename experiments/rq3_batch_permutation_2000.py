"""T21 — Re-run the benign-only batch-separability permutation null with 2000
permutations (Phase 16, R2), so the p-value floor drops from 1/201 = 0.005 to 1/2001.

Pre-registered design (fixed before the first run)
--------------------------------------------------
* Exactly the T5 configuration, obtained by IMPORTING ``batch_null`` from
  ``experiments/rq3_batch_null_and_debug_ablation`` (no copy): benign rows only,
  1134 train-batch vs 133 test-batch, RF (300 trees, balanced, seed 0) and
  MaxAbs + L2 logistic regression, StratifiedKFold(5, shuffle, random_state=0),
  label permutations drawn from ``default_rng(0)`` — the first 200 permutations are
  therefore identical to those of results/p7/t5_batch_null_draws.csv.
* Cells: 4 views x {rf, logreg} = 8. ``--n-perm 2000``.
* p = (1 + #{null >= observed}) / (n_perm + 1), as in T5.
* Prediction written down before running: every observed AUROC (0.905–0.964) lies
  far above the 200-permutation null maxima (0.579–0.606), so all 8 p-values are
  expected to hit the new floor 1/2001 < 0.001. If any cell does NOT, that is the
  finding to report.

Touches benign test rows (no detector, no family labels) -> registered as post-hoc
``t21_batch_perm_2000`` with used_for_model_selection=False.

Outputs (results/p16/, append-only; results/p7/t5_batch_null.csv is left untouched)
  t21_batch_null_2000.csv        view, classifier, observed_auroc, n_perm, null_mean, null_sd, null_p95, null_max, p_perm
  t21_batch_null_2000_draws.csv  view, classifier, perm, auroc
  t21_batch_univariate.csv       same univariate table as T5 (by-product of batch_null)

Run
  .env/bin/python experiments/rq3_batch_permutation_2000.py --estimate-only          # times one parallel batch per cell
  # run as two invocations so each stays under the 4 h rule (API-functions RF alone is ~2.8 h):
  .env/bin/python experiments/rq3_batch_permutation_2000.py --n-perm 2000 --n-jobs 10 --views header entropy imported_dll --tag _a
  .env/bin/python experiments/rq3_batch_permutation_2000.py --n-perm 2000 --n-jobs 10 --views function_call --tag _b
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
from scipy import sparse

from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.posthoc import record
from experiments.rq3_batch_null_and_debug_ablation import _cv_auroc, batch_null

logger = logging.getLogger(__name__)
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
OUT_DIR = Path("results/p16")


def estimate(views, n_perm, n_jobs, classifiers) -> float:
    """Time one PARALLEL batch of ``n_jobs`` permuted-label CV fits per cell (this is what the
    real run does; a single-process timing over-counts logistic regression ~100x because
    OpenBLAS with 12 threads thrashes on the sparse views) and extrapolate; returns hours."""
    from joblib import Parallel, delayed
    total = 0.0
    for vname in views:
        view = ViewLoader().load(vname)
        gw, gwt = view.y_tr == 0, view.y_te == 0
        if sparse.issparse(view.X_tr):
            X = sparse.vstack([sparse.csr_matrix(view.X_tr[gw]), sparse.csr_matrix(view.X_te[gwt])]).astype(np.float64)
        else:
            X = np.vstack([view.X_tr[gw], view.X_te[gwt]]).astype(np.float64)
        y = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        rng = np.random.default_rng(0); perms = [rng.permutation(y) for _ in range(n_jobs)]
        for name in classifiers:
            t0 = time.perf_counter(); Parallel(n_jobs=n_jobs)(delayed(_cv_auroc)(name, X, pm) for pm in perms); dt = time.perf_counter() - t0
            cell = dt * n_perm / n_jobs
            total += cell
            logger.info("  %-13s %-6s %d permuted fits on %d jobs %.1fs -> %d perms ~ %.1f min", vname, name, n_jobs, n_jobs, dt, n_perm, cell / 60)
    hours = total * 1.15 / 3600
    logger.info("ESTIMATE: %.2f h wall for %d permutations x %d cells on %d jobs (+15%% overhead)", hours, n_perm, len(views) * len(classifiers), n_jobs)
    return hours


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--views", nargs="+", default=VIEWS)
    p.add_argument("--classifiers", nargs="+", default=["rf", "logreg"], choices=["rf", "logreg"])
    p.add_argument("--tag", default="", help="suffix for output files when the 8 cells are run in several invocations")
    p.add_argument("--estimate-only", action="store_true")
    a = p.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hours = estimate(a.views, a.n_perm, a.n_jobs, tuple(a.classifiers))
    if a.estimate_only:
        return
    if hours > 4:
        raise SystemExit("estimated > 4 h — stop and ask before running (Phase 16 rule 4)")
    t0 = time.perf_counter()
    r, d, u = batch_null(a.views, a.n_perm, a.n_jobs, tuple(a.classifiers))
    ResultsWriter.write_summary(r, OUT_DIR / f"t21_batch_null_2000{a.tag}.csv")
    ResultsWriter.write_summary(d, OUT_DIR / f"t21_batch_null_2000_draws{a.tag}.csv")
    ResultsWriter.write_summary(u, OUT_DIR / f"t21_batch_univariate{a.tag}.csv")
    record(name="t21_batch_perm_2000",
           purpose="Re-run the T5 benign-only batch-separability permutation null with 2000 label permutations (same estimator, "
                   "folds and RNG; first 200 permutations identical to T5) to lower the p-value floor to 1/2001.",
           config_used={"views": a.views, "classifiers": a.classifiers, "n_perm": a.n_perm,
                        "estimator": "experiments.rq3_batch_null_and_debug_ablation.batch_null", "benign_only": True},
           outputs=[str(OUT_DIR / f"t21_batch_null_2000{a.tag}.csv"), str(OUT_DIR / f"t21_batch_null_2000_draws{a.tag}.csv")],
           notes="Phase 16 R2. results/p7/t5_batch_null.csv (200 permutations) left untouched.")
    # cross-check against T5: observed AUROC must agree to 3 decimals, first 200 draws identical
    t5 = pd.read_csv("results/p7/t5_batch_null.csv"); t5d = pd.read_csv("results/p7/t5_batch_null_draws.csv")
    m = r.merge(t5[["view", "classifier", "observed_auroc", "p_perm", "null_max"]], on=["view", "classifier"], suffixes=("", "_t5"))
    m["obs_match_3dp"] = (m.observed_auroc - m.observed_auroc_t5).abs() < 5e-4
    first200 = d[d.perm < 200].merge(t5d, on=["view", "classifier", "perm"], suffixes=("", "_t5"))
    same = float((first200.auroc - first200.auroc_t5).abs().max()) if len(first200) else float("nan")
    pd.set_option("display.width", 220)
    print(f"\n=== T21: {a.n_perm} permutations ({(time.perf_counter() - t0) / 60:.1f} min) ===")
    print(m[["view", "classifier", "observed_auroc", "obs_match_3dp", "null_mean", "null_sd", "null_max", "null_max_t5", "p_perm", "p_perm_t5"]].round(4).to_string(index=False))
    print(f"max |draw - T5 draw| over the first 200 permutations: {same:.2e}")
    print(u.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
