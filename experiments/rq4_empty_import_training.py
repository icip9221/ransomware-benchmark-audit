"""T4 — the "empty import table => ransomware" shortcut (Phase 7; decision A1).

The audit showed that on the 48 test samples whose imported_dll AND function_call
vectors are all-zero, kNN-cosine has recall 0 but rf/lightgbm/logreg/linsvc have
recall 100% on both sparse views: train contains 52 such vectors, 48 of them
ransomware, so "all-zero => ransomware" is a learnable feature. Causal check:
remove every all-zero-on-both-views sample from TRAIN (test untouched), refit,
and see whether the 48 empty test samples are still caught.

- M1 variant (train-only): LOFO with the 52 empty train rows dropped, filter none,
  views {imported_dll, function_call, header, entropy}, models {rf, lightgbm, logreg}.
- One M3 post-hoc evaluation per view (registered, append-only manifest): fit on
  train-without-empties (85/15 split for the FPR@1% threshold as in M3), score the
  full 518-sample test set; report recall on the 48 empty and 470 non-empty test
  samples and FPR on goodware, next to the primary M3 (empties kept in train)
  read from results/m3_predictions.csv.

  **Field-name caveat (audit F-18).** The column is named ``recall_nonempty470``,
  but its denominator is **not** 470. It is computed over ``rw & ~is_empty`` —
  the **337 ransomware** test rows that are non-empty (385 RW - 48 empty), not
  the 470 non-empty test samples (which would include the 133 goodware). The
  values are correct recalls; only the name is wrong, and it is kept unchanged
  here because the CSV it labels is a frozen registered artifact. Any text
  quoting it must say "recall on the 337 non-empty test ransomware samples".
- Mechanism: there is no explicit "n_dll" count column, so we (a) fit a depth-2
  decision tree on train (imported_dll, function_call) and print its rules, (b)
  report P(ransomware) that rf assigns to an all-zero vector with and without the
  empty rows in train, (c) count all-zero rows per class in train.

Outputs: results/p7/t4_empty_shortcut_m1.csv, results/m3_posthoc/t4_empty_shortcut.csv,
results/p7/t4_empty_shortcut.csv (summary), results/p7/t4_mechanism.txt.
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
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from effdim.experiment import ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import LofoSplitter
from effdim.metrics import auroc, decision_scores, fpr, mcc, select_threshold_at_fpr
from effdim.models import SEEDED_MODELS, cast_for_model, make_model, make_preprocessing_pipeline
from effdim.posthoc import load_locked, record
from experiments.rq4_empty_vectors_lofo import _drop_train_ids, _empty_vector_ids

logger = logging.getLogger(__name__)
VIEWS = ["imported_dll", "function_call", "header", "entropy"]
MODELS = ["rf", "lightgbm", "logreg"]
PREP_SEED = 0


def _prep(view, view_name, fit_idx):
    prep = make_preprocessing_pipeline(view_name, "none", legacy_order=True)
    if prep is None:
        return lambda X: X
    prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx]); return prep.transform


def _m1_fold(view, view_name, hf, gf, tr, te, models_and_seeds, val_size):
    fit_idx, val_idx = train_test_split(tr, test_size=val_size, random_state=PREP_SEED, stratify=view.y_tr[tr])
    tf = _prep(view, view_name, fit_idx); X_fit, X_val, X_te = tf(view.X_tr[fit_idx]), tf(view.X_tr[val_idx]), tf(view.X_tr[te])
    y_fit, y_val, y_te = view.y_tr[fit_idx], view.y_tr[val_idx], view.y_tr[te]
    rows = []
    for m, s in models_and_seeds:
        clf = make_model(m, seed=s); clf.fit(cast_for_model(X_fit, m), y_fit)
        Xt = cast_for_model(X_te, m); y_pred, sc = clf.predict(Xt), decision_scores(clf, Xt)
        thr = select_threshold_at_fpr(y_val, decision_scores(clf, cast_for_model(X_val, m)), 0.01)
        rows.append({"variant": "train_without_empty", "view": view_name, "filter": "none", "held_family": hf, "gw_fold": gf,
                     "model": m, "seed": s, "mcc": mcc(y_te, y_pred), "auroc": auroc(y_te, sc), "fpr_at_thr": fpr(y_te, sc, thr)})
    return rows


def run_m1(views, seeds, n_jobs, val_size):
    rows = []
    for vname, view in views.items():
        rounds = list(LofoSplitter(5, 0).split(view.y_tr, view.fam_tr))
        ms = [(m, s) for m in MODELS for s in ([0] if m not in SEEDED_MODELS else range(seeds))]
        res = Parallel(n_jobs=n_jobs)(delayed(_m1_fold)(view, vname, hf, gf, tr, te, ms, val_size) for hf, gf, tr, te in rounds)
        r = [x for fr in res for x in fr]; rows += r
        logger.info("  M1 %s: median MCC %s", vname, pd.DataFrame(r).groupby("model").mcc.median().round(3).to_dict())
    return pd.DataFrame(rows)


def run_m3(views, empty_test_ids, seeds, val_size):
    rows = []
    for vname, view in views.items():
        fit_idx, val_idx = train_test_split(np.arange(len(view.y_tr)), test_size=val_size, random_state=PREP_SEED, stratify=view.y_tr)
        tf = _prep(view, vname, fit_idx); X_fit, X_val, X_te = tf(view.X_tr[fit_idx]), tf(view.X_tr[val_idx]), tf(view.X_te)
        is_empty = np.isin(view.ids_te, list(empty_test_ids)); rw = view.y_te == 1; gw = ~rw
        for m in MODELS:
            for s in ([0] if m not in SEEDED_MODELS else range(seeds)):
                clf = make_model(m, seed=s); clf.fit(cast_for_model(X_fit, m), view.y_tr[fit_idx])
                Xt = cast_for_model(X_te, m); y_pred, sc = clf.predict(Xt), decision_scores(clf, Xt)
                thr = select_threshold_at_fpr(view.y_tr[val_idx], decision_scores(clf, cast_for_model(X_val, m)), 0.01)
                rows.append({"variant": "train_without_empty", "view": vname, "filter": "none", "model": m, "seed": s,
                             "n_train": int(len(view.y_tr)), "mcc": mcc(view.y_te, y_pred), "auroc": auroc(view.y_te, sc),
                             "recall_empty48": float(y_pred[rw & is_empty].mean()), "recall_nonempty470": float(y_pred[rw & ~is_empty].mean()),
                             "recall_all": float(y_pred[rw].mean()), "fpr_goodware": float(y_pred[gw].mean()), "fpr_at_thr": fpr(view.y_te, sc, thr),
                             "n_empty_rw": int((rw & is_empty).sum())})
        logger.info("  M3 %s done", vname)
    return pd.DataFrame(rows)


def baseline_from_primary_m3(empty_test_ids):
    pr = pd.read_csv("results/m3_predictions.csv"); pr = pr[(pr["filter"] == "none") & pr.model.isin(MODELS) & pr.view.isin(VIEWS)]
    pr["is_empty"] = pr.id.isin(empty_test_ids); rows = []
    for (v, m, s), g in pr.groupby(["view", "model", "seed"]):
        rw = g.y_true == 1
        rows.append({"variant": "primary_m3_train_with_empty", "view": v, "filter": "none", "model": m, "seed": s, "n_train": 1833,
                     "mcc": mcc(g.y_true, g.y_pred), "auroc": auroc(g.y_true, g.score),
                     "recall_empty48": float(g[rw & g.is_empty].y_pred.mean()), "recall_nonempty470": float(g[rw & ~g.is_empty].y_pred.mean()),
                     "recall_all": float(g[rw].y_pred.mean()), "fpr_goodware": float(g[~rw].y_pred.mean())})
    return pd.DataFrame(rows)


def mechanism(views_full: dict, views_noempty: dict, out_path: Path):
    lines = []
    for vname in ["imported_dll", "function_call"]:
        vf, vn = views_full[vname], views_noempty[vname]
        Xf = vf.X_tr; zero_rows = np.asarray((Xf != 0).sum(axis=1)).ravel() == 0
        lines.append(f"[{vname}] all-zero train rows: {int(zero_rows.sum())} (RW {int((zero_rows & (vf.y_tr == 1)).sum())}, GW {int((zero_rows & (vf.y_tr == 0)).sum())})")
        tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(Xf, vf.y_tr)
        names = [str(c) for c in vf.cols]
        lines.append("depth-2 decision tree on full train:\n" + export_text(tree, feature_names=names, show_weights=True))
        z = np.zeros((1, Xf.shape[1]))
        for label, v in (("with empties", vf), ("without empties", vn)):
            rf = make_model("rf", seed=0).fit(v.X_tr, v.y_tr)
            lines.append(f"  rf ({label}): P(ransomware | all-zero vector) = {rf.predict_proba(z)[0, 1]:.3f}; "
                         f"tree-depth-2 ({label}) predicts {DecisionTreeClassifier(max_depth=2, random_state=0).fit(v.X_tr, v.y_tr).predict(z)[0]}")
    txt = "\n".join(lines); out_path.write_text(txt); print(txt)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["m1", "m3", "mechanism", "summary", "all"], default="all")
    p.add_argument("--seeds", type=int, default=10); p.add_argument("--n-jobs", type=int, default=10); p.add_argument("--val-size", type=float, default=0.15)
    a = p.parse_args(argv)
    empty_ids = _empty_vector_ids()
    loader = ViewLoader(); full = {v: loader.load(v) for v in VIEWS}
    empty_train = {i for i in empty_ids if i in set(full["header"].ids_tr.tolist())}; empty_test = {i for i in empty_ids if i in set(full["header"].ids_te.tolist())}
    logger.info("empty vectors: %d total, %d train (dropped), %d test (kept)", len(empty_ids), len(empty_train), len(empty_test))
    noempty = {v: _drop_train_ids(full[v], empty_train) for v in VIEWS}
    out = Path("results/p7"); out.mkdir(parents=True, exist_ok=True)
    m1_path, m3_path = out / "t4_empty_shortcut_m1.csv", Path("results/m3_posthoc/t4_empty_shortcut.csv")
    if a.stage in ("mechanism", "all"):
        mechanism(full, noempty, out / "t4_mechanism.txt")
    if a.stage in ("m1", "all"):
        ResultsWriter.write_summary(run_m1(noempty, a.seeds, a.n_jobs, a.val_size), m1_path)
    m3 = None
    if a.stage in ("m3", "all"):
        m3 = run_m3(noempty, empty_test, a.seeds, a.val_size); ResultsWriter.write_summary(m3, m3_path)
        record(name="t4_empty_shortcut",
               purpose="Causal test of the 'all-zero DLL/API vector => ransomware' shortcut: drop the 52 all-zero train rows, "
                       "refit filter=none models on 4 views, score the untouched 518-sample test set once, and report recall "
                       "separately on the 48 all-zero test samples vs the 470 others.",
               config_used={"views": VIEWS, "models": MODELS, "filter": "none", "seeds": a.seeds, "n_train_after_drop": int(len(noempty["header"].y_tr)),
                            "dropped_train_ids": sorted(empty_train), "locked_params": load_locked()},
               outputs=[str(m3_path)], notes="Test set unchanged; only train rows removed. Same 85/15 val split rule as the primary M3.")
    if a.stage == "summary":
        m3 = pd.read_csv(m3_path)
    if m3 is not None:
        both = pd.concat([baseline_from_primary_m3(empty_test), m3], ignore_index=True)
        s = both.groupby(["view", "model", "variant"]).agg(mcc=("mcc", "median"), auroc=("auroc", "median"), recall_empty48=("recall_empty48", "median"),
                                                          recall_nonempty470=("recall_nonempty470", "median"), fpr_goodware=("fpr_goodware", "median")).round(4).reset_index()
        ResultsWriter.write_summary(s, out / "t4_empty_shortcut.csv"); pd.set_option("display.width", 200); print(s.to_string(index=False))


if __name__ == "__main__":
    main()
