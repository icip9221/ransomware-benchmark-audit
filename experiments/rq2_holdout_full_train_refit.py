"""T6 — protocol sensitivity for audit B7: the primary M3 fitted every model on the 85%
fit split (1833 rows) because 15% was held for the FPR@1% threshold. Here the threshold
is still chosen on that 85/15 split, but the scaler and classifier are then REFIT on all
2157 train rows before scoring the test set once. Filter none, 4 views, 5 models, 10 seeds
for rf/lightgbm. Registered post-hoc; does not replace the primary M3.

**Two of this script's output columns are invalid and must not be reported**
(audit F-12). ``tpr_at_fpr1`` and ``fpr_at_thr`` apply ``thr`` — a threshold
chosen on the validation split using the scores of the *85%-fit* model — to the
scores of the *refit-on-2157* model, which is a different estimator with its own
score scale and calibration. A threshold is not transferable across a refit
without recalibration. The columns are left in the frozen CSV for provenance but
are excluded from ``t6_m3_full_train_refit_summary.csv``, which uses only the
``predict()``-based ``mcc`` / ``auroc`` / ``fpr_goodware`` / ``recall_rw``; the
documented T6 conclusion (median MCC changes by about -0.003) rests entirely on
those and is unaffected. A correct version would need cross-fitted or
out-of-fold calibration for the full-data model.

Outputs: results/m3_posthoc/t6_m3_full_train_refit.csv, results/p7/t6_m3_full_train_refit_summary.csv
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
from sklearn.model_selection import train_test_split

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.metrics import auroc, decision_scores, fpr, mcc, select_threshold_at_fpr, tpr_at_fpr
from effdim.models import MODEL_NAMES, SEEDED_MODELS, cast_for_model, make_model, make_preprocessing_pipeline
from effdim.posthoc import load_locked, record

logger = logging.getLogger(__name__)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--seeds", type=int, default=10); a = p.parse_args(argv)
    rows = []
    for v in DEFAULT_VIEWS:
        view = ViewLoader().load(v); n = len(view.y_tr)
        fit_idx, val_idx = train_test_split(np.arange(n), test_size=0.15, random_state=0, stratify=view.y_tr)
        for m in MODEL_NAMES:
            for s in ([0] if m not in SEEDED_MODELS else range(a.seeds)):
                # step 1: threshold from the 85/15 split (as in the primary M3)
                prep = make_preprocessing_pipeline(v, "none", legacy_order=True); tf = (lambda X: X) if prep is None else prep.fit(view.X_tr[fit_idx]).transform
                clf = make_model(m, seed=s); clf.fit(cast_for_model(tf(view.X_tr[fit_idx]), m), view.y_tr[fit_idx])
                thr = select_threshold_at_fpr(view.y_tr[val_idx], decision_scores(clf, cast_for_model(tf(view.X_tr[val_idx]), m)), 0.01)
                # step 2: refit scaler + classifier on ALL train rows, score test once
                prep = make_preprocessing_pipeline(v, "none", legacy_order=True); tf = (lambda X: X) if prep is None else prep.fit(view.X_tr).transform
                clf = make_model(m, seed=s); clf.fit(cast_for_model(tf(view.X_tr), m), view.y_tr)
                Xt = cast_for_model(tf(view.X_te), m); y_pred, sc = clf.predict(Xt), decision_scores(clf, Xt); gw = view.y_te == 0
                rows.append({"view": v, "filter": "none", "model": m, "seed": s, "n_train_fit": n, "mcc": mcc(view.y_te, y_pred), "auroc": auroc(view.y_te, sc),
                             "fpr_goodware": float(y_pred[gw].mean()), "recall_rw": float(y_pred[~gw].mean()),
                             # INVALID — see module docstring (audit F-12): thr comes from the
                             # 85%-fit model, these scores from the refit model. Kept for
                             # provenance, never summarised, never reported.
                             "invalid_tpr_at_fpr1": tpr_at_fpr(view.y_te, sc, thr), "invalid_fpr_at_thr": fpr(view.y_te, sc, thr)})
        logger.info("  %s done", v)
    df = pd.DataFrame(rows); m3_path = Path("results/m3_posthoc/t6_m3_full_train_refit.csv"); ResultsWriter.write_summary(df, m3_path)
    record(name="t6_m3_full_train_refit", purpose="Protocol sensitivity (audit B7): refit scaler+classifier on all 2157 train rows (threshold still from the 85/15 split) "
           "and score the test set once, filter none, 20 (view, model) combinations, to quantify how much the primary M3 (fit on 1833 rows) is affected.",
           config_used={"views": list(DEFAULT_VIEWS), "models": list(MODEL_NAMES), "filter": "none", "seeds": a.seeds, "locked_params": load_locked()},
           outputs=[str(m3_path)], notes="Sensitivity analysis only; the primary M3 numbers remain the reported ones.")
    base = pd.read_csv("results/m3_results.csv"); base = base[base["filter"] == "none"]
    pr = pd.read_csv("results/m3_predictions.csv"); pr = pr[pr["filter"] == "none"]
    bfpr = pr.groupby(["view", "model", "seed"]).apply(lambda g: float(g[g.y_true == 0].y_pred.mean())).rename("fpr_goodware").reset_index()
    b = base.merge(bfpr, on=["view", "model", "seed"]).groupby(["view", "model"]).agg(m3_mcc=("mcc", "median"), m3_auroc=("auroc", "median"), m3_fpr=("fpr_goodware", "median"))
    r = df.groupby(["view", "model"]).agg(refit_mcc=("mcc", "median"), refit_auroc=("auroc", "median"), refit_fpr=("fpr_goodware", "median"))
    s = b.join(r); s["delta_mcc"] = s.refit_mcc - s.m3_mcc; s["delta_auroc"] = s.refit_auroc - s.m3_auroc; s["delta_fpr"] = s.refit_fpr - s.m3_fpr
    s = s.reset_index().round(4); ResultsWriter.write_summary(s, Path("results/p7/t6_m3_full_train_refit_summary.csv"))
    pd.set_option("display.width", 200); print(s.to_string(index=False)); print("median delta:", s[["delta_mcc", "delta_auroc", "delta_fpr"]].median().round(4).to_dict())


if __name__ == "__main__":
    main()
