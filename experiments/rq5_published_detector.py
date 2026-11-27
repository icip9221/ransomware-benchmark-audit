"""T33 — reproduce the benchmark authors' detector and audit it with the paper's protocol (Phase 17, review M10).

Why
---
The manuscript audits the Moreira et al. (2024) benchmark with five instrument
classifiers but never runs the benchmark's own detector. The peer review (Major Comment
10) asks for that detector to be reproduced and put through the same diagnostics.

Source: Moreira, Moreira, Sales Jr., "A comprehensive analysis combining structural
features for detection of new ransomware families", JISA 81 (2024) 103716
(doi:10.1016/j.jisa.2024.103716). Read before this script was written:
  * features: "combined without 3-gram" = header (VT thr 0, 77) + imported DLL (VT
    p = 0.999, 275) + function call (APIs merged, VT p = 0.99, 1,084) + section entropy
    (131) = 1,567, min-max scaled on the training set (Section 3.3, Table 3). The released
    ``dataset/CSVs/Combined/combined_without_3gram.csv`` has exactly these 1,567 columns,
    training values in [0, 1].
  * detector: soft-voting ensemble of LR, RF and XGB with the Table C.1 hyperparameters
    for "Combined without 3-gram": LR(C=20, max_iter=180, penalty=l2, solver=liblinear),
    RF(n_estimators=125, max_features=sqrt, other defaults), XGB(booster=gbtree,
    colsample_bytree=0.7, learning_rate=0.1, max_depth=6, n_estimators=200,
    tree_method=hist, objective=binary:logistic). Equal voting weights.
  * DNRF protocol (Sections 3.4 and 4): train on the 25 training families and all
    training goodware; test each of the 15 test families separately against an equal
    number of randomly drawn goodware (topped up so that the test set has at least 30
    files), positive class = ransomware; repeat ten times; "Weighted Avg." over families
    weighted by each family's test-set size (verified: Table 10's per-family values with
    those weights give exactly 97.53 / 96.36 / 97.52 / 96.41). The training-family DNRF
    (Table 8, 98.41% accuracy) is the same procedure with a training family and training
    goodware held out.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Ten repeats r = 0..9: RF / XGB random_state = r; goodware draws ``default_rng(r)``.
(1) Published protocol on the 15 test families: per-family accuracy, precision, recall,
    F-measure (positive = ransomware), mean over repeats; weighted average as above;
    compared with Table 10 / Table 9. Also MCC on each per-family set.
(2) Published protocol on the 25 training families (Table 8 analogue): for each family
    and repeat, train on the other 24 families and the remaining training goodware.
(3) The audit's own measurements on the pooled official test set (518 files, the same
    fitted models): accuracy, MCC, AUROC, ransomware recall, benign FPR at 0.5, per-family
    AUROC distribution, threshold decomposition, and recall on test ransomware whose
    vector occurs verbatim in training versus not.
(4) The audit's LOFO protocol on the training side (LofoSplitter(5, 0), 125 rounds,
    repeats 0-2) and the LOFO-minus-holdout gap in MCC and AUROC.
(5) Benign-only batch test on the authors' representation (1,134 vs 133 benign;
    ``effdim.audit.benign_batch_separability``, RF + LR, 200 permutations).
(1), (3) and (5) refit and score on the official test set -> one post-hoc registry entry
``t33_moreira_ensemble``. Caveat stated in advance: the authors' variance-threshold
selection and min-max ranges were computed on the whole training set, so in (2) and (4)
the held-out training family took part in that (unsupervised) preprocessing.
Prediction written down before running: (1) reproduces the published weighted accuracy
within about one point; (3) gives MCC around 0.9 with a worst family well below the
median; (5) separates the benign batches at AUROC > 0.9.

Outputs (results/p17/)
  t33_dnrf_test.csv, t33_dnrf_train.csv (per family x repeat), t33_holdout.csv,
  t33_per_family_auroc.csv, t33_threshold.csv, t33_seen.csv, t33_lofo.csv, t33_batch.csv,
  t33_summary.csv; pooled-test predictions results/m3_posthoc/t33_predictions.csv

Run
  .env/bin/python experiments/rq5_published_detector.py --n-jobs 10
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
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from xgboost import XGBClassifier

from effdim import audit
from effdim.experiment import ResultsWriter
from effdim.load import TEST_GW_ID_RANGE, TEST_RW_ID_RANGE, TRAIN_GW_ID_RANGE, TRAIN_RW_ID_RANGE
from effdim.lofo import LofoSplitter
from effdim.posthoc import POSTHOC_DIR, record
from experiments.rq2_duplicate_vectors import signatures

logger = logging.getLogger(__name__)

PATH = "dataset/CSVs/Combined/combined_without_3gram.csv"
PUBLISHED_TEST = {"accuracy": 0.9753, "precision": 0.9636, "recall": 0.9752, "f1": 0.9641}
PUBLISHED_TRAIN = {"accuracy": 0.9841, "precision": 0.9889, "recall": 0.9794, "f1": 0.9836}
MIN_TEST = 30
REPEATS = 10
OUT_DIR = Path("results/p17")


def in_range(ids, r):
    return (ids >= r[0]) & (ids < r[1])


def load():
    d = pd.read_csv(PATH)
    ids = d.ID.to_numpy()
    tr = in_range(ids, TRAIN_GW_ID_RANGE) | in_range(ids, TRAIN_RW_ID_RANGE)
    te = in_range(ids, TEST_GW_ID_RANGE) | in_range(ids, TEST_RW_ID_RANGE)
    assert tr.sum() == 2157 and te.sum() == 518 and not (tr & te).any()
    X = d.iloc[:, 4:].to_numpy(np.float64)
    assert X.shape[1] == 1567
    y, fam = d.RG.to_numpy().astype(int), d.family.to_numpy()
    return X[tr], y[tr], fam[tr], X[te], y[te], fam[te], ids[te]


def ensemble(seed):
    return VotingClassifier(voting="soft", n_jobs=1, estimators=[
        ("lr", LogisticRegression(C=20, max_iter=180, penalty="l2", solver="liblinear")),
        ("rf", RandomForestClassifier(n_estimators=125, max_features="sqrt", random_state=seed, n_jobs=1)),
        ("xgb", XGBClassifier(booster="gbtree", colsample_bytree=0.7, learning_rate=0.1, max_depth=6,
                              n_estimators=200, tree_method="hist", objective="binary:logistic",
                              random_state=seed, n_jobs=1)),
    ])


def binary_metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "mcc": matthews_corrcoef(y, pred)}


def family_sets(fam_rw_idx: dict, gw_idx: np.ndarray, rng) -> dict:
    """Published DNRF test sets: a family's ransomware + max(n, 30 - n) goodware drawn without replacement."""
    out = {}
    for f, ridx in fam_rw_idx.items():
        n_g = max(len(ridx), MIN_TEST - len(ridx))
        out[f] = (ridx, rng.choice(gw_idx, n_g, replace=False))
    return out


def test_repeat(r, Xtr, ytr, Xte, yte, fte):
    clf = ensemble(r).fit(Xtr, ytr)
    s = clf.predict_proba(Xte)[:, 1]
    pred = (s >= 0.5).astype(int)
    rng = np.random.default_rng(r)
    fam_rw = {f: np.flatnonzero((yte == 1) & (fte == f)) for f in np.unique(fte[yte == 1])}
    rows = []
    for f, (ridx, gidx) in family_sets(fam_rw, np.flatnonzero(yte == 0), rng).items():
        idx = np.r_[ridx, gidx]
        rows.append({"repeat": r, "family": f, "n_rw": len(ridx), "n_gw": len(gidx), **binary_metrics(yte[idx], pred[idx])})
    return rows, s, pred


def train_repeat(r, Xtr, ytr, ftr):
    rng = np.random.default_rng(r)
    gw = np.flatnonzero(ytr == 0)
    rows = []
    for f in np.unique(ftr[ytr == 1]):
        ridx = np.flatnonzero((ytr == 1) & (ftr == f))
        gidx = rng.choice(gw, max(len(ridx), MIN_TEST - len(ridx)), replace=False)
        te = np.r_[ridx, gidx]
        tr = np.setdiff1d(np.arange(len(ytr)), te)
        pred = ensemble(r).fit(Xtr[tr], ytr[tr]).predict(Xtr[te])
        rows.append({"repeat": r, "family": f, "n_rw": len(ridx), "n_gw": len(gidx), **binary_metrics(ytr[te], pred)})
    return rows


def lofo_job(r, Xtr, ytr, tr_idx, te_idx, held, gwf):
    s = ensemble(r).fit(Xtr[tr_idx], ytr[tr_idx]).predict_proba(Xtr[te_idx])[:, 1]
    y, pred = ytr[te_idx], (s >= 0.5).astype(int)
    return {"repeat": r, "held_family": held, "gw_fold": gwf, "mcc": matthews_corrcoef(y, pred),
            "auroc": roc_auc_score(y, s), "recall": float(pred[y == 1].mean()), "fpr": float(pred[y == 0].mean())}


def weighted(d: pd.DataFrame, keys=("accuracy", "precision", "recall", "f1", "mcc")) -> dict:
    per = d.groupby("family")[list(keys) + ["n_rw", "n_gw"]].mean()
    w = per.n_rw + per.n_gw
    return {k: float((per[k] * w).sum() / w.sum()) for k in keys}


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--lofo-repeats", type=int, default=3)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)
    out = a.out_dir
    Xtr, ytr, ftr, Xte, yte, fte, idte = load()

    # (1) + (3): published protocol on the test families, and the pooled official test set
    res = Parallel(n_jobs=a.n_jobs)(delayed(test_repeat)(r, Xtr, ytr, Xte, yte, fte) for r in range(a.repeats))
    dnrf_test = pd.DataFrame([row for rows, _, _ in res for row in rows])
    tr_sig = set(signatures(Xtr))
    seen = np.array([s in tr_sig for s in signatures(Xte)])
    hold, fam_auc, thr, seen_rows, preds = [], [], [], [], []
    for r, (_, s, pred) in enumerate(res):
        rw = yte == 1
        hold.append({"repeat": r, **binary_metrics(yte, pred), "auroc": roc_auc_score(yte, s),
                     "fpr": float(pred[~rw].mean())})
        tab, _ = audit.per_family_auroc(yte, s, fte)
        fam_auc.append(tab.assign(repeat=r))
        ts, _ = audit.threshold_decomposition(yte, s, fte, 0.5)
        thr.append({"repeat": r, **ts})
        seen_rows.append({"repeat": r, "n_rw_seen": int((seen & rw).sum()), "n_bn_seen": int((seen & ~rw).sum()),
                          "recall_seen": float(pred[seen & rw].mean()) if (seen & rw).any() else np.nan,
                          "recall_unseen": float(pred[~seen & rw].mean())})
        preds.append(pd.DataFrame({"repeat": r, "id": idte, "family": fte, "y_true": yte, "y_pred": pred, "score": s}))
    hold, fam_auc = pd.DataFrame(hold), pd.concat(fam_auc)
    logger.info("published protocol, test families: %s", {k: round(v, 4) for k, v in weighted(dnrf_test).items()})

    # (2): published protocol on the training families
    dnrf_train = pd.DataFrame([row for rows in Parallel(n_jobs=a.n_jobs)(
        delayed(train_repeat)(r, Xtr, ytr, ftr) for r in range(a.repeats)) for row in rows])
    logger.info("published protocol, training families: %s", {k: round(v, 4) for k, v in weighted(dnrf_train).items()})

    # (4): the audit's LOFO protocol
    rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(ytr, ftr))
    lofo = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(delayed(lofo_job)(r, Xtr, ytr, tr, te, h, g)
                                                  for h, g, tr, te in rounds for r in range(a.lofo_repeats)))

    # (5): benign-only batch test on the authors' representation
    b = np.r_[Xtr[ytr == 0], Xte[yte == 0]]
    lab = np.r_[np.zeros((ytr == 0).sum()), np.ones((yte == 0).sum())].astype(int)
    batch = audit.benign_batch_separability(b, lab, n_perm=a.n_perm, seed=0, n_jobs=a.n_jobs)

    wt, wtr = weighted(dnrf_test), weighted(dnrf_train)
    fam_med = fam_auc.groupby("family").auroc.median()
    per_fam_test = dnrf_test.groupby("family")[["n_rw", "n_gw", "accuracy", "recall", "mcc"]].mean()
    hm = hold.median(numeric_only=True)
    bt = batch.set_index("classifier")
    summary = {
        **{f"published_test_{k}": v for k, v in PUBLISHED_TEST.items()},
        **{f"reproduced_test_{k}": v for k, v in wt.items()},
        **{f"published_train_{k}": v for k, v in PUBLISHED_TRAIN.items()},
        **{f"reproduced_train_{k}": v for k, v in wtr.items()},
        "worst_family_accuracy": float(per_fam_test.accuracy.min()),
        "worst_family": str(per_fam_test.accuracy.idxmin()),
        "worst_family_recall": float(per_fam_test.recall.min()),
        **{f"pooled_{k}": float(hm[k]) for k in ("accuracy", "mcc", "auroc", "recall", "fpr")},
        "pooled_family_auroc_median": float(fam_med.median()), "pooled_family_auroc_worst": float(fam_med.min()),
        "pooled_families_auroc_below_0.9": int((fam_med < 0.9).sum()),
        "oracle_shared_gain": float(pd.DataFrame(thr).calibration_gain.median()),
        "oracle_family_gain": float(pd.DataFrame(thr).median_family_gain.median()),
        "n_rw_seen": int(seen_rows[0]["n_rw_seen"]),
        "recall_seen": float(pd.DataFrame(seen_rows).recall_seen.median()),
        "recall_unseen": float(pd.DataFrame(seen_rows).recall_unseen.median()),
        "lofo_mcc": float(lofo.mcc.median()), "lofo_auroc": float(lofo.auroc.median()),
        "gap_mcc": float(lofo.mcc.median() - hm["mcc"]), "gap_auroc": float(lofo.auroc.median() - hm["auroc"]),
        "batch_auroc_rf": float(bt.loc["rf", "observed_auroc"]), "batch_auroc_lr": float(bt.loc["logreg", "observed_auroc"]),
        "batch_null_max_rf": float(bt.loc["rf", "null_max"]), "batch_p_rf": float(bt.loc["rf", "p_perm"]),
    }
    summ = pd.DataFrame([{"quantity": k, "value": v} for k, v in summary.items()])

    ResultsWriter.write_summary(dnrf_test, out / "t33_dnrf_test.csv")
    ResultsWriter.write_summary(dnrf_train, out / "t33_dnrf_train.csv")
    ResultsWriter.write_summary(hold, out / "t33_holdout.csv")
    ResultsWriter.write_summary(fam_auc, out / "t33_per_family_auroc.csv")
    ResultsWriter.write_summary(pd.DataFrame(thr), out / "t33_threshold.csv")
    ResultsWriter.write_summary(pd.DataFrame(seen_rows), out / "t33_seen.csv")
    ResultsWriter.write_summary(lofo, out / "t33_lofo.csv")
    ResultsWriter.write_summary(batch, out / "t33_batch.csv")
    sp = ResultsWriter.write_summary(summ, out / "t33_summary.csv")
    pp = ResultsWriter.write_summary(pd.concat(preds), POSTHOC_DIR / "t33_predictions.csv")
    record(name="t33_moreira_ensemble",
           purpose="Peer review M10: the benchmark authors' detector (soft-voting LR + RF + XGB, Table C.1 "
                   "hyperparameters, combined features without 3-gram) reproduced with the published per-family DNRF "
                   "protocol on the 15 test families, scored on the pooled official test set, and a benign-only batch "
                   "test on the same representation.",
           config_used={"representation": PATH, "repeats": a.repeats, "lofo_repeats": a.lofo_repeats, "n_perm": a.n_perm,
                        "LR": "C=20,max_iter=180,l2,liblinear", "RF": "n_estimators=125,max_features=sqrt",
                        "XGB": "gbtree,colsample_bytree=0.7,lr=0.1,max_depth=6,n_estimators=200,hist"},
           outputs=[str(sp), str(pp)], notes="Reproduction of a published detector; not used for model selection.")
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(per_fam_test.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
