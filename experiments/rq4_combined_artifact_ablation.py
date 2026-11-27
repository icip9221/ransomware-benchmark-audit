"""T2 — combined4 ablation of pre-registered artifact columns (Phase 7; audit #54).

P6.5 reported combined4 + l1_lr + rf (M3 MCC 0.937, FPR 1.5%) and the progress
report claimed it "does not depend on the artifact columns" without testing it.
Three exclusion groups, fixed in advance:

  (i)   ARTIFACT = header ARCH ∪ SURVIVOR (P6.2 lists, from the exploratory data analysis)
                   ∪ {DEBUG_VA, DEBUG_Size} (strongest goodware-batch columns of header, V5)
  (ii)  BATCH20  = top-5 goodware-batch columns per view from
                   results/p6/p61b_top_batch_columns.csv (chosen on goodware only -> legal)
  (iii) BOTH     = (i) ∪ (ii)

For each group: M1 (125 LOFO folds) for combined4 × {none, l1_lr} × {rf, lightgbm},
then ONE M3 evaluation registered in results/m3_posthoc/manifest.json (append-only,
run_index). The 'full' rows come from P6.5 (results/p6/p65_combined4_m1.csv and
results/m3_posthoc/p65_combined4.csv) and are not recomputed.

Outputs: results/p7/t2_combined4_ablation_m1.csv, results/m3_posthoc/t2_combined4_ablation.csv,
results/p7/t2_combined4_ablation_summary.csv.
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
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from effdim.experiment import ResultsWriter
from effdim.load import COMBINED_PARTS, COMBINED_SEP, COMBINED_VIEW, ViewData, ViewLoader, combined_blocks
from effdim.lofo import LofoSplitter
from effdim.metrics import auroc, decision_scores, mcc
from effdim.models import SEEDED_MODELS, cast_for_model, make_model
from effdim.posthoc import load_locked, record
from experiments.rq4_header_ablation import ARCH, SURVIVOR
from experiments.rq4_combined_view import PREP_SEED, build_prep, prepare

logger = logging.getLogger(__name__)
MODELS = ["rf", "lightgbm"]
FILTERS = ["none", "l1_lr"]
DEBUG_COLS = ["DEBUG_VA", "DEBUG_Size"]


def exclusion_groups() -> dict[str, list[str]]:
    artifact = [f"header{COMBINED_SEP}{c}" for c in ARCH + SURVIVOR + DEBUG_COLS]
    top = pd.read_csv("results/p6/p61b_top_batch_columns.csv")
    top = top[(top.group == "goodware") & (top["rank"] <= 5)]
    batch20 = [f"{v}{COMBINED_SEP}{c}" for v, c in zip(top.view, top.column)]
    return {"minus_ARTIFACT": artifact, "minus_BATCH20": batch20, "minus_BOTH": sorted(set(artifact) | set(batch20))}


def drop_columns(view: ViewData, cols_to_drop: list[str]) -> ViewData:
    keep = ~np.isin(view.cols, cols_to_drop)
    missing = [c for c in cols_to_drop if c not in set(view.cols)]
    if missing:
        raise ValueError(f"columns not in combined4: {missing}")
    return ViewData(name=view.name, X_tr=view.X_tr[:, keep], X_te=view.X_te[:, keep], y_tr=view.y_tr, y_te=view.y_te,
                    fam_tr=view.fam_tr, fam_te=view.fam_te, cols=view.cols[keep], ids_tr=view.ids_tr, ids_te=view.ids_te)


def _fold(view, config, filt, blocks, locked, k, hf, gf, tr, te, models_and_seeds):
    base = {"config": config, "view": COMBINED_VIEW, "filter": filt, "held_family": hf, "gw_fold": gf}
    X_fit, y_fit, _Xv, _yv, X_te, y_te, n_kept = prepare(view, filt, blocks, locked, k, tr, te)
    rows = []
    for model, seed in models_and_seeds:
        clf = make_model(model, seed=seed); clf.fit(cast_for_model(X_fit, model), y_fit)
        Xt = cast_for_model(X_te, model); y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
        rows.append({**base, "model": model, "seed": seed, "n_cols_kept": n_kept, "mcc": mcc(y_te, y_pred), "auroc": auroc(y_te, scores)})
    return rows


def run_m1(views: dict, locked, k, seeds, n_jobs, dry_run=False):
    rows = []
    for config, view in views.items():
        blocks = combined_blocks(view.cols)
        rounds = list(LofoSplitter(5, 0).split(view.y_tr, view.fam_tr))
        if dry_run:
            rounds = rounds[:2]
        ms = [(m, s) for m in MODELS for s in ([0] if (dry_run or m not in SEEDED_MODELS) else range(seeds))]
        for filt in FILTERS:
            t0 = time.perf_counter()
            res = Parallel(n_jobs=n_jobs)(delayed(_fold)(view, config, filt, blocks, locked, k, hf, gf, tr, te, ms) for hf, gf, tr, te in rounds)
            r = [x for fr in res for x in fr]; rows += r
            d = pd.DataFrame(r); logger.info("  M1 %s %s: %.1f min, n_cols=%d, median MCC %s", config, filt, (time.perf_counter() - t0) / 60,
                                             int(d.n_cols_kept.median()), d.groupby("model").mcc.median().round(3).to_dict())
    return pd.DataFrame(rows)


def run_m3(views: dict, locked, k, seeds):
    rows = []
    for config, view in views.items():
        blocks = combined_blocks(view.cols)
        fit_idx, _ = train_test_split(np.arange(len(view.y_tr)), test_size=0.15, random_state=PREP_SEED, stratify=view.y_tr)
        for filt in FILTERS:
            prep = build_prep(filt, blocks, locked, k)
            prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx])
            n_kept = int(prep.named_steps["selector"].mask_.sum()) if "selector" in prep.named_steps else view.X_tr.shape[1]
            X_fit, X_te = prep.transform(view.X_tr[fit_idx]), prep.transform(view.X_te)
            gw = view.y_te == 0
            for model in MODELS:
                for seed in range(seeds):
                    clf = make_model(model, seed=seed); clf.fit(cast_for_model(X_fit, model), view.y_tr[fit_idx])
                    Xt = cast_for_model(X_te, model); y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
                    rows.append({"config": config, "view": COMBINED_VIEW, "filter": filt, "model": model, "seed": seed, "n_cols_kept": n_kept,
                                 "mcc": mcc(view.y_te, y_pred), "auroc": auroc(view.y_te, scores),
                                 "fpr_goodware": float(y_pred[gw].mean()), "recall_rw": float(y_pred[~gw].mean())})
            logger.info("  M3 %s %s n_cols=%d", config, filt, n_kept)
    return pd.DataFrame(rows)


def summarize(m1: pd.DataFrame, m3: pd.DataFrame) -> pd.DataFrame:
    p1 = pd.read_csv("results/p6/p65_combined4_m1.csv"); p3 = pd.read_csv("results/m3_posthoc/p65_combined4.csv")
    p1 = p1[p1["filter"].isin(FILTERS) & p1.model.isin(MODELS)].assign(config="full"); p3 = p3[p3["filter"].isin(FILTERS) & p3.model.isin(MODELS)].assign(config="full")
    m1 = pd.concat([p1, m1], ignore_index=True); m3 = pd.concat([p3, m3], ignore_index=True)
    s1 = m1[m1.mcc.notna()].groupby(["config", "filter", "model"]).agg(n_cols=("n_cols_kept", "median"), m1_mcc=("mcc", "median"), m1_auroc=("auroc", "median"))
    s3 = m3.groupby(["config", "filter", "model"]).agg(m3_n_cols=("n_cols_kept", "first"), m3_mcc=("mcc", "median"), m3_auroc=("auroc", "median"),
                                                       m3_fpr_goodware=("fpr_goodware", "median"), m3_recall_rw=("recall_rw", "median"))
    s = s1.join(s3).reset_index(); s["gap_mcc"] = s.m1_mcc - s.m3_mcc
    order = {"full": 0, "minus_ARTIFACT": 1, "minus_BATCH20": 2, "minus_BOTH": 3}
    return s.sort_values(["filter", "model", "config"], key=lambda c: c.map(order) if c.name == "config" else c).round(4)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["m1", "m3", "summary", "all"], default="all")
    p.add_argument("--seeds", type=int, default=10); p.add_argument("--n-jobs", type=int, default=10); p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    locked = load_locked(); k = sum(locked[x]["k"] for x in COMBINED_PARTS)
    full = ViewLoader().load(COMBINED_VIEW); groups = exclusion_groups()
    views = {name: drop_columns(full, cols) for name, cols in groups.items()}
    for name, cols in groups.items():
        logger.info("%s: drop %d columns -> %d remain", name, len(cols), views[name].X_tr.shape[1])
    out = Path("results/p7"); out.mkdir(parents=True, exist_ok=True)
    m1_path, m3_path = out / "t2_combined4_ablation_m1.csv", Path("results/m3_posthoc/t2_combined4_ablation.csv")
    if a.dry_run:
        d = run_m1(views, locked, k, 1, a.n_jobs, dry_run=True); print(d.groupby(["config", "filter", "model"]).mcc.median().round(3)); return
    m1 = m3 = None
    if a.stage in ("m1", "all"):
        m1 = run_m1(views, locked, k, a.seeds, a.n_jobs); ResultsWriter.write_summary(m1, m1_path)
    if a.stage in ("m3", "all"):
        m3 = run_m3(views, locked, k, a.seeds); ResultsWriter.write_summary(m3, m3_path)
        record(name="t2_combined4_ablation",
               purpose="Ablate pre-registered artifact/batch column groups from combined4 and re-evaluate "
                       "combined4 x {none, l1_lr} x {rf, lightgbm} on the test set once per group, to test the "
                       "P6.5 claim that combined4+l1_lr+rf does not depend on the identified artifact columns.",
               config_used={"view": COMBINED_VIEW, "filters": FILTERS, "models": MODELS, "seeds": a.seeds, "topk_budget": k,
                            "exclusion_groups": groups, "locked_params": locked},
               outputs=[str(m3_path)],
               notes="Groups fixed before running: ARCH/SURVIVOR from the exploratory data analysis via P6.2, DEBUG_* from the "
                     "goodware-only batch importance (V5), BATCH20 = top-5 goodware-batch columns per view (p61b). "
                     "Step order legacy (BlockMaxAbsScaler then selector) as in P6.5 for comparability.")
    if a.stage == "summary":
        m1, m3 = pd.read_csv(m1_path), pd.read_csv(m3_path)
    if m1 is not None and m3 is not None:
        s = summarize(m1, m3); ResultsWriter.write_summary(s, out / "t2_combined4_ablation_summary.csv")
        pd.set_option("display.width", 200); print(s.to_string(index=False))


if __name__ == "__main__":
    main()
