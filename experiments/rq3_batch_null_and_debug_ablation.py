"""T5 — (a) header ablation of DEBUG_VA/DEBUG_Size (strongest goodware-batch columns, not in
the P6.2 lists) alone and together with SURVIVOR; M1 + one registered M3 post-hoc; rf, lightgbm.
(b) Permutation null for the goodware batch-separability test (P6.1b): >= 200 label
permutations for RF (300 trees, balanced) AND logistic regression (L2, MinMax), 4 views,
plus univariate AUROC of msvcrt.dll, Overlay, DEBUG_VA, RESOURCE_Size, _cexit.

Outputs: results/p7/t5_header_debug_ablation_m1.csv, results/m3_posthoc/t5_header_debug_ablation.csv,
results/p7/t5_header_debug_ablation_summary.csv, results/p7/t5_batch_null.csv, results/p7/t5_batch_null_draws.csv,
results/p7/t5_batch_univariate.csv.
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.posthoc import load_locked, record
from experiments.rq4_header_ablation import SURVIVOR, drop_columns, run_m1, run_m3

logger = logging.getLogger(__name__)
DEBUG = ["DEBUG_VA", "DEBUG_Size"]
CONFIGS = {"minus_DEBUG": DEBUG, "minus_DEBUG_SURVIVOR": DEBUG + SURVIVOR}
UNIVARIATE = {"imported_dll": ["msvcrt.dll"], "entropy": ["Overlay"], "header": ["DEBUG_VA", "DEBUG_Size", "RESOURCE_Size"], "function_call": ["_cexit"]}


def _clf(name, seed=0):
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1, class_weight="balanced")
    return make_pipeline(MaxAbsScaler(), LogisticRegression(penalty="l2", C=1.0, max_iter=5000, class_weight="balanced", random_state=seed))


def _cv_auroc(name, X, y, seed=0):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(roc_auc_score(y, cross_val_predict(_clf(name, seed), X, y, cv=cv, method="predict_proba")[:, 1]))


def batch_null(views, n_perm, n_jobs, classifiers=("rf", "logreg")):
    """``classifiers`` (Phase 16): subset of ("rf", "logreg") to run; default = both, as in Phase 7."""
    rows, draws, uni = [], [], []
    for vname in views:
        view = ViewLoader().load(vname); gw = view.y_tr == 0; gwt = view.y_te == 0
        X = sparse.vstack([sparse.csr_matrix(view.X_tr[gw]), sparse.csr_matrix(view.X_te[gwt])]).astype(np.float64) if sparse.issparse(view.X_tr) \
            else np.vstack([view.X_tr[gw], view.X_te[gwt]]).astype(np.float64)
        y = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        for name in classifiers:
            obs = _cv_auroc(name, X, y)
            rng = np.random.default_rng(0); perms = [rng.permutation(y) for _ in range(n_perm)]
            nulls = np.array(Parallel(n_jobs=n_jobs)(delayed(_cv_auroc)(name, X, pm) for pm in perms))
            rows.append({"view": vname, "classifier": name, "observed_auroc": obs, "n_perm": n_perm, "null_mean": nulls.mean(), "null_sd": nulls.std(),
                         "null_p95": float(np.quantile(nulls, 0.95)), "null_max": nulls.max(), "p_perm": (1 + (nulls >= obs).sum()) / (n_perm + 1)})
            draws += [{"view": vname, "classifier": name, "perm": i, "auroc": float(x)} for i, x in enumerate(nulls)]
            logger.info("  %s %s: observed %.3f, null max %.3f, p = %.4f", vname, name, obs, nulls.max(), rows[-1]["p_perm"])
        Xd = X.toarray() if sparse.issparse(X) else X
        for c in UNIVARIATE.get(vname, []):
            j = list(view.cols).index(c); a = roc_auc_score(y, Xd[:, j])
            uni.append({"view": vname, "column": c, "univariate_auroc": max(a, 1 - a), "frac_nonzero_train_batch": float((Xd[y == 0, j] != 0).mean()),
                        "frac_nonzero_test_batch": float((Xd[y == 1, j] != 0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(draws), pd.DataFrame(uni)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["ablation", "null", "all"], default="all")
    p.add_argument("--seeds", type=int, default=10); p.add_argument("--n-jobs", type=int, default=10); p.add_argument("--n-perm", type=int, default=200)
    a = p.parse_args(argv); out = Path("results/p7"); out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("ablation", "all"):
        base = ViewLoader().load("header"); views = {n: drop_columns(base, d) for n, d in CONFIGS.items()}
        m1 = run_m1(views, a.seeds, a.n_jobs, 0.15, out / "t5_header_debug_ablation_m1.csv")
        m3_path = Path("results/m3_posthoc/t5_header_debug_ablation.csv"); m3 = run_m3(views, a.seeds, 0.15, m3_path)
        record(name="t5_header_debug_ablation",
               purpose="Ablate DEBUG_VA/DEBUG_Size (the strongest goodware-batch columns of header, identified on goodware only) "
                       "alone and with SURVIVOR, and re-evaluate header+{rf,lightgbm} on the test set once per configuration.",
               config_used={"view": "header", "models": ["rf", "lightgbm"], "filter": "none", "seeds": a.seeds, "configs": CONFIGS, "locked_params": load_locked()["header"]},
               outputs=[str(m3_path)], notes="Complements P6.2 (ARCH/SURVIVOR). Column choice pre-registered in the post-audit decision record.")
        p62 = pd.read_csv("results/p6/p62_header_ablation_summary.csv")
        s1 = m1.groupby(["config", "model"])[["mcc", "auroc"]].median().add_prefix("m1_"); s3 = m3.groupby(["config", "model"])[["mcc", "auroc", "fpr_goodware", "recall_rw"]].median().add_prefix("m3_")
        s = pd.concat([m3.groupby(["config", "model"]).n_cols.first(), s1, s3], axis=1).reset_index()
        s = pd.concat([p62[p62.config.isin(["full", "minus_SURVIVOR", "minus_BOTH"])], s], ignore_index=True)
        ResultsWriter.write_summary(s, out / "t5_header_debug_ablation_summary.csv"); pd.set_option("display.width", 200); print(s.round(3).to_string(index=False))
    if a.stage in ("null", "all"):
        r, d, u = batch_null(["header", "entropy", "imported_dll", "function_call"], a.n_perm, a.n_jobs)
        ResultsWriter.write_summary(r, out / "t5_batch_null.csv"); ResultsWriter.write_summary(d, out / "t5_batch_null_draws.csv"); ResultsWriter.write_summary(u, out / "t5_batch_univariate.csv")
        print(r.round(4).to_string(index=False)); print(u.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
