"""T32 — the LOFO-to-holdout gap restricted to evaluation files whose vector the model has not seen (Phase 17).

Why
---
T29 found that on the two import views a large share of evaluation files reproduce a
training vector exactly: 174 of 385 test ransomware (DLL) are detected at recall 0.977
against 0.51-0.67 for the rest, and 46.9% of training ransomware (DLL) share their
vector with another training family, so a LOFO fold also sees many of its held-out
vectors. Both sides of the headline gap (median LOFO minus holdout MCC 0.226 over the
twenty unfiltered configurations) may therefore partly measure recognition of
duplicated vectors rather than generalisation. This script recomputes both sides on
the files whose exact view vector does not occur among the rows the model was fitted on.

Pre-registered design (fixed before the first run)
--------------------------------------------------
"Seen" = the file's raw view vector (byte-identical, ``t29_duplicates_grouped.signatures``)
occurs among the FIT rows of its protocol (the 85% fit split; the 15% validation rows and
the evaluation rows themselves do not count).
M1 (train only): the e3 protocol re-run for filter = none, the four views and five
models, through ``e3_filters_lofo._prepare_fold`` (same LofoSplitter(5, 0), same fit/val
split, same scaler) and ``effdim.models.make_model``; RF ten seeds, LightGBM one seed
(its ten e3 seeds are identical; asserted on the first fold), others one. Every fold's
full-set MCC must equal the stored results/e3/<view>_none_<model>.csv row to 1e-9 (run
stops otherwise). Metrics are then recomputed on the unseen subset of each fold; a fold
whose unseen subset lacks ransomware or benign rows is dropped from that metric and
counted.
M3 (re-read of results/m3_predictions.csv, nothing refitted): fit rows = M3's split
(train_test_split(arange(2157), 0.15, random_state=0, stratify=y)); metrics per seed on
the unseen test rows, seed median.
Reported per configuration and as the median over the twenty: M1, M3 and gap on all
files (must reproduce 0.226 / 0.074) and on unseen files, for MCC and AUROC, plus the
number of unseen evaluation files.
Prediction written down before running: header and entropy are unchanged (almost no
duplicates); on DLL/API both M1 and M3 drop on the unseen subset; the median gap over
twenty configurations changes by less than 0.05 because twelve of the twenty
configurations are on views without duplicates.

Outputs (results/p17/)
  t32_m1_folds.csv   view, model, seed, held_family, gw_fold, mcc/auroc all + unseen, n unseen
  t32_m3_unseen.csv  view, model, seed, mcc/auroc all + unseen, n unseen
  t32_gap.csv        per configuration; t32_summary.csv medians over configurations

Run
  .env/bin/python experiments/rq2_gap_never_fitted.py --n-jobs 10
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
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split

from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.lofo import LofoSplitter
from effdim.metrics import decision_scores
from effdim.models import cast_for_model, make_model
from experiments.pipeline_lofo_m1 import _prepare_fold
from experiments.rq2_duplicate_vectors import signatures

logger = logging.getLogger(__name__)

VIEWS = ["header", "entropy", "imported_dll", "function_call"]
MODELS = ["logreg", "linsvc", "knn", "rf", "lightgbm"]
SEEDS = {"rf": list(range(10))}
OUT_DIR = Path("results/p17")


def subset_metrics(y, pred, score, mask) -> dict:
    y, pred, score = y[mask], pred[mask], score[mask]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    out = {"n_rw_unseen": n1, "n_bn_unseen": n0}
    if n1 == 0 or n0 == 0:
        return out | {"mcc_unseen": np.nan, "auroc_unseen": np.nan, "recall_unseen": np.nan, "fpr_unseen": np.nan}
    return out | {"mcc_unseen": float(matthews_corrcoef(y, pred)), "auroc_unseen": float(roc_auc_score(y, score)),
                  "recall_unseen": float(pred[y == 1].mean()), "fpr_unseen": float(pred[y == 0].mean())}


def fold_job(view, view_name, sig, held, gwf, train_idx, test_idx):
    X_fit, y_fit, X_val, y_val, X_test, y_test, _ = _prepare_fold(view, view_name, "none", train_idx, test_idx,
                                                                  50, {}, 0.15, False)
    fit_idx, _ = train_test_split(train_idx, test_size=0.15, random_state=0, stratify=view.y_tr[train_idx])
    seen_set = set(sig[fit_idx])
    unseen = np.array([s not in seen_set for s in sig[test_idx]])
    rows = []
    for m in MODELS:
        for seed in SEEDS.get(m, [0]):
            clf = make_model(m, seed=seed).fit(cast_for_model(X_fit, m), y_fit)
            Xt = cast_for_model(X_test, m)
            pred, score = clf.predict(Xt), decision_scores(clf, Xt)
            rows.append({"view": view_name, "model": m, "seed": seed, "held_family": held, "gw_fold": gwf,
                         "mcc": float(matthews_corrcoef(y_test, pred)), "auroc": float(roc_auc_score(y_test, score)),
                         **subset_metrics(y_test, pred, score, unseen)})
    return rows


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)
    loader = ViewLoader()

    # ---- M1
    frames = []
    for v in VIEWS:
        view = loader.load(v)
        sig = signatures(view.X_tr)
        rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
        res = Parallel(n_jobs=a.n_jobs)(delayed(fold_job)(view, v, sig, h, g, tr, te) for h, g, tr, te in rounds)
        d = pd.DataFrame([r for rows in res for r in rows])
        for m in MODELS:
            ref = pd.read_csv(f"results/e3/{v}_none_{m}.csv")
            ref = ref[ref.mcc.notna()]
            if m == "lightgbm":
                assert ref.groupby(["held_family", "gw_fold"]).mcc.nunique().max() == 1, "LightGBM e3 seeds differ"
                ref = ref[ref.seed == 0]
            j = d[d.model == m].merge(ref[["held_family", "gw_fold", "seed", "mcc"]], on=["held_family", "gw_fold", "seed"],
                                      suffixes=("", "_e3"))
            if len(j) != len(ref) or not np.allclose(j.mcc, j.mcc_e3, atol=1e-9):
                raise SystemExit(f"{v}/{m}: re-run does not reproduce results/e3 (rows {len(j)}/{len(ref)})")
        logger.info("M1 %s: %d rows reproduced e3; unseen RW per fold median %.0f", v, len(d), d.n_rw_unseen.median())
        frames.append(d)
    m1 = pd.concat(frames, ignore_index=True)
    ResultsWriter.write_summary(m1, a.out_dir / "t32_m1_folds.csv")

    # ---- M3 (re-read)
    pred = pd.read_csv("results/m3_predictions.csv")
    pred = pred[pred["filter"] == "none"]
    rows = []
    for v in VIEWS:
        view = loader.load(v)
        fit_idx, _ = train_test_split(np.arange(len(view.y_tr)), test_size=0.15, random_state=0, stratify=view.y_tr)
        seen_set = set(signatures(view.X_tr)[fit_idx])
        unseen_by_id = dict(zip(view.ids_te, [s not in seen_set for s in signatures(view.X_te)]))
        for (m, seed), g in pred[pred.view == v].groupby(["model", "seed"]):
            y, yp, sc = g.y_true.to_numpy(), g.y_pred.to_numpy(), g.score.to_numpy()
            mask = g.id.map(unseen_by_id).to_numpy(bool)
            rows.append({"view": v, "model": m, "seed": seed, "mcc": float(matthews_corrcoef(y, yp)),
                         "auroc": float(roc_auc_score(y, sc)), **subset_metrics(y, yp, sc, mask)})
    m3 = pd.DataFrame(rows)
    ResultsWriter.write_summary(m3, a.out_dir / "t32_m3_unseen.csv")

    # ---- gaps (e3 M1 medians are over all fold x seed rows; RF has ten seeds, others one distinct value)
    a1 = m1.groupby(["view", "model"])[["mcc", "auroc", "mcc_unseen", "auroc_unseen"]].median()
    a3 = m3.groupby(["view", "model"])[["mcc", "auroc", "mcc_unseen", "auroc_unseen", "n_rw_unseen", "n_bn_unseen"]].median()
    gap = a1.join(a3, lsuffix="_m1", rsuffix="_m3").reset_index()
    for k in ("mcc", "auroc", "mcc_unseen", "auroc_unseen"):
        gap[f"gap_{k}"] = gap[f"{k}_m1"] - gap[f"{k}_m3"]
    p61 = pd.read_csv("results/p6/p61_gap_by_metric.csv").set_index(["view", "model"])
    chk = gap.set_index(["view", "model"]).join(p61[["gap_mcc"]], rsuffix="_p61")
    if not np.allclose(chk.gap_mcc, chk.gap_mcc_p61, atol=5e-4):
        raise SystemExit("all-file gap does not reproduce p61_gap_by_metric")
    dropped = m1.groupby(["view", "model"]).mcc_unseen.apply(lambda s: int(s.isna().sum())).rename("m1_rows_without_unseen_class")
    gap = gap.join(dropped, on=["view", "model"])
    ResultsWriter.write_summary(gap, a.out_dir / "t32_gap.csv")
    summ = pd.DataFrame([
        {"quantity": q, "all_files": float(gap[f"{q}"].median()), "unseen_files": float(gap[f"{q.replace('gap_mcc', 'gap_mcc_unseen').replace('gap_auroc', 'gap_auroc_unseen')}"].median())}
        for q in ("gap_mcc", "gap_auroc")
    ] + [
        {"quantity": "configs with positive MCC gap", "all_files": int((gap.gap_mcc > 0).sum()),
         "unseen_files": int((gap.gap_mcc_unseen > 0).sum())},
        {"quantity": "median holdout MCC", "all_files": float(gap.mcc_m3.median()), "unseen_files": float(gap.mcc_unseen_m3.median())},
        {"quantity": "median LOFO MCC", "all_files": float(gap.mcc_m1.median()), "unseen_files": float(gap.mcc_unseen_m1.median())},
    ])
    for v in VIEWS:
        g = gap[gap.view == v]
        summ.loc[len(summ)] = {"quantity": f"median MCC gap, {v}", "all_files": float(g.gap_mcc.median()),
                               "unseen_files": float(g.gap_mcc_unseen.median())}
    ResultsWriter.write_summary(summ, a.out_dir / "t32_summary.csv")
    pd.set_option("display.width", 220)
    print(gap.round(3).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
