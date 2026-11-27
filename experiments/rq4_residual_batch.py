"""T9 — is the collection batch still separable AFTER the pre-registered artifact columns are removed?

Phase 8 (second-audit finding A2). P6.1b/T5 established that train-batch and
test-batch **goodware** are separable at AUROC 0.92-0.96 with a permutation null
of 0.5. T2 then removed 30 pre-registered artifact columns from combined4 and
found LightGBM unaffected. The step that was never taken is the one that decides
whether "unaffected by removing those 30 columns" may be written as "does not
depend on collection artifacts": **measuring how much batch signal the remaining
11 056 columns still carry.**

Four column sets are tested, in increasing order of relevance to the claim:

  full_11086      every combined4 column
  minus_BOTH      the 30 pre-registered artifact/batch columns removed (T2 group iii)
  l1_full         only the columns L1-LR actually keeps on the full view (428)
  l1_minus_BOTH   only the columns L1-LR keeps after the removal (301)
                  -> this is literally the feature matrix the recommended
                     LightGBM configuration sees; if batch is separable here,
                     "artifact-free" is not writable.

Design matches P6.1b/T5 exactly so the numbers are comparable: goodware only
(ransomware is excluded outright, so no family and no detector label is
involved), RF(300, balanced) and L2 logistic regression on MaxAbs-scaled input,
5-fold StratifiedKFold, AUROC of cross_val_predict probabilities, and a
label-permutation null for the two minus_BOTH sets.

The L1-LR masks are fit on the 1 833-row fit split of train only (PREP_SEED,
same split as P6.5/T2), never on test.

Reads X_te (goodware rows only) -> registered in results/m3_posthoc/manifest.json.
Fits only diagnostic batch classifiers, never a detector, and feeds nothing back
into model selection.

Outputs: results/p8/t9_residual_batch.csv, results/p8/t9_residual_batch_null.csv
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
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

from effdim.experiment import ResultsWriter
from effdim.load import COMBINED_VIEW, ViewLoader, combined_blocks
from effdim.posthoc import load_locked, record
from experiments.pipeline_lofo_m1 import PREP_SEED
from experiments.rq4_combined_view import build_prep
from experiments.rq4_combined_artifact_ablation import exclusion_groups

logger = logging.getLogger(__name__)

CLASSIFIERS = ("rf", "logreg")


def _clf(name: str, seed: int = 0):
    """Identical to T5's batch classifiers, so AUROCs are directly comparable."""
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1,
            class_weight="balanced",
        )
    return make_pipeline(
        MaxAbsScaler(),
        LogisticRegression(penalty="l2", C=1.0, max_iter=5000, class_weight="balanced",
                           random_state=seed),
    )


def _cv_auroc(name: str, X, y, seed: int = 0) -> float:
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(_clf(name, seed), X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def l1_mask(view, locked: dict, k: int, cols_to_drop: list[str]) -> np.ndarray:
    """Boolean mask over the FULL combined4 column list of what L1-LR keeps.

    The selector is fit on the 1 833-row fit split of train only, exactly as in
    P6.5/T2, after dropping ``cols_to_drop``. The returned mask is expressed in
    full-view coordinates so the dropped columns are simply False.
    """
    keep = ~np.isin(view.cols, cols_to_drop)
    sub_cols = view.cols[keep]
    fit_idx, _val_idx = train_test_split(
        np.arange(len(view.y_tr)), test_size=0.15, random_state=PREP_SEED, stratify=view.y_tr
    )
    prep = build_prep("l1_lr", combined_blocks(sub_cols), locked, k)
    prep.fit(view.X_tr[:, keep][fit_idx], view.y_tr[fit_idx])
    sub_mask = prep.named_steps["selector"].mask_
    mask = np.zeros(len(view.cols), dtype=bool)
    mask[np.flatnonzero(keep)[sub_mask]] = True
    return mask


def goodware_matrix(view, mask: np.ndarray):
    """(X, y) for the batch task: goodware rows only, y = 1 for the test batch."""
    gw_tr, gw_te = view.y_tr == 0, view.y_te == 0
    X = sparse.vstack(
        [sparse.csr_matrix(view.X_tr[gw_tr][:, mask]), sparse.csr_matrix(view.X_te[gw_te][:, mask])]
    ).astype(np.float64)
    y = np.r_[np.zeros(int(gw_tr.sum())), np.ones(int(gw_te.sum()))].astype(int)
    return X, y


def run(n_perm: int, n_jobs: int, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    locked = load_locked()
    k = sum(locked[v]["k"] for v in ("header", "imported_dll", "function_call", "entropy"))
    view = ViewLoader().load(COMBINED_VIEW)
    drop = exclusion_groups()["minus_BOTH"]

    all_cols = np.ones(len(view.cols), dtype=bool)
    kept_cols = ~np.isin(view.cols, drop)
    logger.info("fitting L1-LR masks on the 1833-row train fit split (never on test)")
    masks = {
        "full_11086": all_cols,
        "minus_BOTH": kept_cols,
        "l1_full": l1_mask(view, locked, k, []),
        "l1_minus_BOTH": l1_mask(view, locked, k, drop),
    }

    rows = []
    for name, mask in masks.items():
        X, y = goodware_matrix(view, mask)
        rec = {"column_set": name, "n_cols": int(mask.sum()),
               "n_train_batch": int((y == 0).sum()), "n_test_batch": int((y == 1).sum())}
        for clf_name in CLASSIFIERS:
            rec[f"batch_auroc_{clf_name}"] = _cv_auroc(clf_name, X, y)
        rows.append(rec)
        logger.info("  %-14s n_cols=%5d  rf=%.4f  logreg=%.4f",
                    name, rec["n_cols"], rec["batch_auroc_rf"], rec["batch_auroc_logreg"])

    null_rows = []
    for name in ("minus_BOTH", "l1_minus_BOTH"):
        X, y = goodware_matrix(view, masks[name])
        for clf_name in CLASSIFIERS:
            obs = next(r[f"batch_auroc_{clf_name}"] for r in rows if r["column_set"] == name)
            rng = np.random.default_rng(0)
            perms = [rng.permutation(y) for _ in range(n_perm)]
            nulls = np.array(Parallel(n_jobs=n_jobs)(
                delayed(_cv_auroc)(clf_name, X, pm) for pm in perms
            ))
            null_rows.append({
                "column_set": name, "classifier": clf_name, "observed_auroc": obs,
                "n_perm": n_perm, "null_mean": float(nulls.mean()), "null_sd": float(nulls.std()),
                "null_p95": float(np.quantile(nulls, 0.95)), "null_max": float(nulls.max()),
                "p_perm": float((1 + (nulls >= obs).sum()) / (n_perm + 1)),
            })
            logger.info("  null %-14s %-6s observed %.4f, null max %.4f, p = %.4f",
                        name, clf_name, obs, nulls.max(), null_rows[-1]["p_perm"])

    df, null_df = pd.DataFrame(rows), pd.DataFrame(null_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    ResultsWriter.write_summary(df, out_dir / "t9_residual_batch.csv")
    ResultsWriter.write_summary(null_df, out_dir / "t9_residual_batch_null.csv")
    return df, null_df


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("results/p8"))
    p.add_argument("--dry-run", action="store_true", help="10 permutations instead of --n-perm")
    a = p.parse_args(argv)

    out_dir = (a.out_dir / "dryrun") if a.dry_run else a.out_dir
    df, null_df = run(10 if a.dry_run else a.n_perm, a.n_jobs, out_dir)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(null_df.round(4).to_string(index=False))

    if not a.dry_run:
        record(
            name="t9_residual_batch",
            purpose="Second-audit A2: measure how much train/test collection-batch signal the "
                    "combined4 columns still carry after the 30 pre-registered artifact columns "
                    "are removed, including the exact L1-LR-selected feature set the recommended "
                    "LightGBM configuration sees. Goodware only: no ransomware row, no family and "
                    "no detector label is involved; no detector is fitted.",
            config_used={"view": COMBINED_VIEW, "classifiers": list(CLASSIFIERS),
                         "column_sets": {k_: int(v) for k_, v in
                                         zip(df.column_set, df.n_cols)},
                         "n_perm": a.n_perm, "prep_seed": PREP_SEED,
                         "locked_params": load_locked()},
            outputs=[str(a.out_dir / "t9_residual_batch.csv"),
                     str(a.out_dir / "t9_residual_batch_null.csv")],
            notes="Exclusion group and protocol pre-registered; decides whether the LightGBM "
                  "configuration may be described as artifact-independent (audit finding: it may "
                  "not be, unless residual batch separability is at the null).",
        )


if __name__ == "__main__":
    main()
