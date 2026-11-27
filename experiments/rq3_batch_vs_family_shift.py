"""P6.1b — is the M1->M3 gap family shift, or just a different collection batch?

P6.1 established the gap is real (not prior, not threshold placement). It could
still have two very different causes, and the paper's value depends on which:

  (1) LOFO is intrinsically optimistic about unseen families
      -> a methodological warning that generalizes beyond this dataset
  (2) this dataset's train and test are two separate collection efforts, so M3
      carries a batch shift stacked on top of the family shift
      -> a dataset-specific observation, much weaker

the exploratory data analysis already shows (2) is present to some degree (32/64-bit
skew, msvcrt.dll reversing direction, Overlay entropy). This script measures how
much, using the fact that **goodware has no families**:

  domain classifier on goodware:    train-batch GW vs test-batch GW
      -> can only pick up collection/provenance differences. AUROC ~0.5 means the
         batches are indistinguishable; ~1.0 means the split is trivially
         separable and batch shift is severe.
  domain classifier on ransomware:  train RW vs test RW
      -> picks up batch shift AND family novelty together.

The gap between those two AUROCs is what family novelty adds on top of batch.

Second, cheaper check from logs already written: the FPR@1% operating point is
calibrated on train-batch validation goodware in both protocols, so comparing the
FPR it actually achieves on M1 goodware (same batch) vs M3 goodware (new batch)
isolates the batch effect at the deployed threshold.

Reads X_test, so it is registered in results/m3_posthoc/manifest.json. It fits
only diagnostic domain classifiers, never a detector, and feeds nothing back into
model selection.

Outputs: results/m3_posthoc/p61b_domain_shift.csv,
         results/p6/p61b_fpr_transfer.csv,
         results/p6/p61b_top_batch_columns.csv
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
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.models import MODEL_NAMES, SCALED_VIEWS
from effdim.posthoc import load_locked, record

logger = logging.getLogger(__name__)

VIEW_ORDER = ["header", "entropy", "imported_dll", "function_call"]


def _stack(a, b):
    if sparse.issparse(a) or sparse.issparse(b):
        return sparse.vstack([sparse.csr_matrix(a), sparse.csr_matrix(b)]).tocsr()
    return np.vstack([np.asarray(a), np.asarray(b)])


def domain_auroc(X_train_batch, X_test_batch, seed: int = 0) -> dict:
    """Cross-validated AUROC for telling the two collection batches apart."""
    X = _stack(X_train_batch, X_test_batch)
    y = np.concatenate([np.zeros(X_train_batch.shape[0]), np.ones(X_test_batch.shape[0])]).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    out = {}
    for name, clf in [
        ("rf", RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed,
                                      n_jobs=1, class_weight="balanced")),
        ("logreg", LogisticRegression(penalty="l2", C=1.0, max_iter=2000, random_state=seed,
                                      class_weight="balanced")),
    ]:
        Xc = X.astype(np.float64) if sparse.issparse(X) else X
        proba = cross_val_predict(clf, Xc, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        out[f"domain_auroc_{name}"] = float(roc_auc_score(y, proba))
    out["n_train_batch"] = int(X_train_batch.shape[0])
    out["n_test_batch"] = int(X_test_batch.shape[0])
    return out


def top_batch_columns(view, group: str, seed: int = 0, top_n: int = 10) -> pd.DataFrame:
    """Which columns most betray the collection batch (RF impurity importance)."""
    if group == "goodware":
        A, B = view.X_tr[view.y_tr == 0], view.X_te[view.y_te == 0]
    else:
        A, B = view.X_tr[view.y_tr == 1], view.X_te[view.y_te == 1]
    X = _stack(A, B)
    y = np.concatenate([np.zeros(A.shape[0]), np.ones(B.shape[0])]).astype(int)
    clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed,
                                 n_jobs=1, class_weight="balanced")
    clf.fit(X.astype(np.float64) if sparse.issparse(X) else X, y)
    imp = clf.feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    return pd.DataFrame(
        {"view": view.name, "group": group, "rank": np.arange(1, len(idx) + 1),
         "column": view.cols[idx], "importance": imp[idx].round(4)}
    )


def fpr_transfer(views: list[str], e3_dir: Path, m3_path: Path) -> pd.DataFrame:
    """FPR actually achieved at the FPR@1%-calibrated threshold: M1 goodware vs M3 goodware.

    Both protocols calibrate the threshold on a validation split of train-batch
    goodware, so any jump on M3 is the new batch, not the new families.
    """
    m3 = pd.read_csv(m3_path)
    m3 = m3[m3["filter"] == "none"]
    rows = []
    for v in views:
        for model in MODEL_NAMES:
            p = e3_dir / f"{v}_none_{model}.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            d = d[d["fpr_at_thr"].notna()]
            g = m3[(m3["view"] == v) & (m3["model"] == model)]
            if d.empty or g.empty:
                continue
            rows.append(
                {
                    "view": v, "model": model,
                    "m1_fpr_same_batch_gw": round(float(d["fpr_at_thr"].median()), 4),
                    "m3_fpr_new_batch_gw": round(float(g["fpr_at_thr"].median()), 4),
                    "fpr_inflation": round(float(g["fpr_at_thr"].median() - d["fpr_at_thr"].median()), 4),
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=[v for v in VIEW_ORDER if v in DEFAULT_VIEWS])
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--m3-results", type=Path, default=Path("results/m3_results.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    loader = ViewLoader()
    domain_rows, col_frames = [], []
    for v in args.views:
        view = loader.load(v)
        logger.info("P6.1b: domain classifiers for view '%s'", v)
        for group, (A, B) in {
            "goodware": (view.X_tr[view.y_tr == 0], view.X_te[view.y_te == 0]),
            "ransomware": (view.X_tr[view.y_tr == 1], view.X_te[view.y_te == 1]),
        }.items():
            res = domain_auroc(A, B, seed=args.seed)
            domain_rows.append({"view": v, "group": group, **res})
            logger.info("  %-10s rf=%.3f logreg=%.3f", group, res["domain_auroc_rf"], res["domain_auroc_logreg"])
            col_frames.append(top_batch_columns(view, group, seed=args.seed))

    domain = pd.DataFrame(domain_rows)
    pd.set_option("display.width", 200)

    print("\n=== Domain-classifier AUROC: can a model tell the two collection batches apart? ===")
    print("    goodware has no families, so its AUROC is pure batch/provenance shift")
    print(domain.round(4).to_string(index=False))

    wide = domain.pivot(index="view", columns="group", values="domain_auroc_rf")
    wide["family_novelty_adds"] = (wide["ransomware"] - wide["goodware"]).round(4)
    print("\n=== How much does family novelty add on top of batch shift (RF AUROC)? ===")
    print(wide.round(4).to_string())

    fpr = fpr_transfer(args.views, args.e3_dir, args.m3_results)
    print("\n=== FPR at the FPR@1%-calibrated threshold: same-batch goodware vs new-batch goodware ===")
    print(fpr.to_string(index=False))
    print(f"\nmedian FPR inflation across the 20 combinations: {fpr['fpr_inflation'].median():+.4f}")

    cols = pd.concat(col_frames, ignore_index=True)
    print("\n=== Columns that most betray the collection batch, goodware only (top 5 per view) ===")
    print(cols[cols["group"] == "goodware"].groupby("view").head(5).to_string(index=False))

    ResultsWriter.write_summary(domain, Path("results/m3_posthoc/p61b_domain_shift.csv"))
    ResultsWriter.write_summary(fpr, Path("results/p6/p61b_fpr_transfer.csv"))
    ResultsWriter.write_summary(cols, Path("results/p6/p61b_top_batch_columns.csv"))

    record(
        name="p61b_batch_vs_family_shift",
        purpose=(
            "Separate collection-batch shift from family shift in the M1->M3 gap by training "
            "diagnostic domain classifiers (train-batch vs test-batch) on goodware, which has no "
            "families, and on ransomware. No detector is trained or selected; the locked "
            "configuration is untouched."
        ),
        config_used={"views": args.views, "seed": args.seed, "cv": "StratifiedKFold(5, shuffle, seed)",
                     "locked_params": load_locked()},
        outputs=["results/m3_posthoc/p61b_domain_shift.csv"],
        notes="Diagnostic only: the classifiers predict which collection batch a sample came from.",
    )


if __name__ == "__main__":
    main()
