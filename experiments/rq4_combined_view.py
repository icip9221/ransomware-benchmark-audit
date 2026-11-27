"""P6.5 — does the dead-column question still matter once all four views are stacked?

Every result so far is per-view, but nobody deploys a single view. The practical
question is whether, after concatenating header + imported_dll + function_call +
entropy (11 086 columns), filtering still changes anything — and whether stacking
narrows the M1 -> M3 gap that P6.1 measured and P6.1b traced to a collection-batch
difference.

Setup, and where it deviates from the study protocol:

- The stacked view is sparse (effdim.load.ViewLoader.load_combined). Scaling the
  dense blocks therefore uses BlockMaxAbsScaler rather than MinMaxScaler, which
  cannot take sparse input; for non-negative data the two agree except on the
  lower endpoint of the 24 header columns whose minimum is positive.
- MFS is applied per sub-view block with that block's own locked m
  (BlockwiseMFSSelector), because one global m would silently re-tune three of
  the four views.
- The top-k budget k is the sum of the four locked k values, so "same budget" is
  preserved against the per-view experiments.
- kNN / LinearSVC / LogisticRegression run one seed, rf / lightgbm ten, as in E3.

Outputs: results/p6/p65_combined4_m1.csv (per-fold M1 rows),
         results/m3_posthoc/p65_combined4.csv (one M3 evaluation, registered),
         results/p6/p65_combined4_summary.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from effdim.experiment import ResultsWriter
from effdim.filters import (
    BlockMaxAbsScaler,
    BlockwiseMFSSelector,
    Chi2TopK,
    L1LRSelector,
    OracleASelector,
)
from effdim.load import COMBINED_PARTS, COMBINED_VIEW, ViewData, ViewLoader, combined_blocks
from effdim.lofo import LofoSplitter
from effdim.metrics import aupr, auroc, decision_scores, f1_rw, fpr, mcc
from effdim.models import MODEL_NAMES, SEEDED_MODELS, cast_for_model, make_model
from effdim.posthoc import load_locked, record

logger = logging.getLogger(__name__)

PREP_SEED = 0
DENSE_BLOCKS = ("header", "entropy")
FILTERS = ["none", "mfs", "chi2_topk", "l1_lr", "oracle_a"]


def build_prep(filter_name: str, blocks: dict[str, np.ndarray], locked: dict, k: int) -> Pipeline:
    dense_mask = np.zeros(len(next(iter(blocks.values()))), dtype=bool)
    for b in DENSE_BLOCKS:
        dense_mask |= blocks[b]
    steps: list[tuple[str, Any]] = [("scaler", BlockMaxAbsScaler(dense_mask))]

    if filter_name == "mfs":
        params = {b: {kk: locked[b][kk] for kk in ("m", "tau", "delta")} for b in blocks}
        steps.append(("selector", BlockwiseMFSSelector(blocks, params)))
    elif filter_name == "chi2_topk":
        steps.append(("selector", Chi2TopK(k=k)))
    elif filter_name == "l1_lr":
        steps.append(("selector", L1LRSelector(k=k, seed=PREP_SEED)))
    elif filter_name == "oracle_a":
        steps.append(("selector", OracleASelector()))
    return Pipeline(steps)


def prepare(view: ViewData, filter_name: str, blocks, locked, k, train_idx, test_idx, val_size=0.15):
    X, y, fam = view.X_tr, view.y_tr, view.fam_tr
    fit_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, random_state=PREP_SEED, stratify=y[train_idx]
    )
    prep = build_prep(filter_name, blocks, locked, k)
    fit_params: dict[str, Any] = {}
    if filter_name == "mfs":
        fit_params["selector__family"] = fam[fit_idx]
    elif filter_name == "oracle_a":
        fit_params["selector__oracle_X_ref"] = X[test_idx]
    prep.fit(X[fit_idx], y[fit_idx], **fit_params)
    n_kept = int(prep.named_steps["selector"].mask_.sum()) if "selector" in prep.named_steps else X.shape[1]
    if n_kept == 0:
        raise ValueError("selector kept 0 columns")
    return (prep.transform(X[fit_idx]), y[fit_idx], prep.transform(X[val_idx]), y[val_idx],
            prep.transform(X[test_idx]), y[test_idx], n_kept)


def _fold(view, filter_name, blocks, locked, k, held_family, gw_fold, train_idx, test_idx, models_and_seeds):
    base = {"view": COMBINED_VIEW, "filter": filter_name, "held_family": held_family, "gw_fold": gw_fold}
    try:
        X_fit, y_fit, _Xv, _yv, X_te, y_te, n_kept = prepare(
            view, filter_name, blocks, locked, k, train_idx, test_idx
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("fold prep failed (%s, fam=%s): %s", filter_name, held_family, exc)
        return [{**base, "model": m, "seed": s, "n_cols_kept": 0, "mcc": np.nan, "auroc": np.nan}
                for m, s in models_and_seeds]
    rows = []
    for model, seed in models_and_seeds:
        try:
            clf = make_model(model, seed=seed)
            clf.fit(cast_for_model(X_fit, model), y_fit)
            Xt = cast_for_model(X_te, model)
            y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
            rows.append({**base, "model": model, "seed": seed, "n_cols_kept": n_kept,
                         "mcc": mcc(y_te, y_pred), "auroc": auroc(y_te, scores)})
        except Exception as exc:  # noqa: BLE001
            logger.warning("round failed (%s/%s): %s", filter_name, model, exc)
            rows.append({**base, "model": model, "seed": seed, "n_cols_kept": n_kept,
                         "mcc": np.nan, "auroc": np.nan})
    return rows


def run_m1(view, blocks, locked, k, filters, seeds, n_jobs, out_path) -> pd.DataFrame:
    rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
    models_and_seeds = [(m, s) for m in MODEL_NAMES
                        for s in ([0] if m not in SEEDED_MODELS else list(range(seeds)))]
    all_rows = []
    for filt in filters:
        t0 = time.perf_counter()
        res = Parallel(n_jobs=n_jobs)(
            delayed(_fold)(view, filt, blocks, locked, k, hf, gf, tr, te, models_and_seeds)
            for (hf, gf, tr, te) in rounds
        )
        rows = [r for fr in res for r in fr]
        all_rows.extend(rows)
        d = pd.DataFrame(rows)
        med = d[d["mcc"].notna()].groupby("model")["mcc"].median().round(3).to_dict()
        logger.info("  M1 filter=%-10s %5.1f min  n_cols=%s  median MCC=%s",
                    filt, (time.perf_counter() - t0) / 60,
                    int(d["n_cols_kept"].median()), med)
    df = pd.DataFrame(all_rows)
    ResultsWriter.write_summary(df, out_path)
    return df


def run_m3(view, blocks, locked, k, filters, seeds, out_path) -> pd.DataFrame:
    idx = np.arange(len(view.y_tr))
    fit_idx, val_idx = train_test_split(idx, test_size=0.15, random_state=PREP_SEED, stratify=view.y_tr)
    rows = []
    for filt in filters:
        prep = build_prep(filt, blocks, locked, k)
        fit_params: dict[str, Any] = {}
        if filt == "mfs":
            fit_params["selector__family"] = view.fam_tr[fit_idx]
        elif filt == "oracle_a":
            fit_params["selector__oracle_X_ref"] = view.X_te
        prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx], **fit_params)
        n_kept = (int(prep.named_steps["selector"].mask_.sum())
                  if "selector" in prep.named_steps else view.X_tr.shape[1])
        X_fit, X_te = prep.transform(view.X_tr[fit_idx]), prep.transform(view.X_te)
        for model in MODEL_NAMES:
            for seed in ([0] if model not in SEEDED_MODELS else list(range(seeds))):
                clf = make_model(model, seed=seed)
                clf.fit(cast_for_model(X_fit, model), view.y_tr[fit_idx])
                Xt = cast_for_model(X_te, model)
                y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
                gw = view.y_te == 0
                rows.append({
                    "view": COMBINED_VIEW, "filter": filt, "model": model, "seed": seed,
                    "n_cols_kept": n_kept, "mcc": mcc(view.y_te, y_pred),
                    "f1_rw": f1_rw(view.y_te, y_pred), "aupr": aupr(view.y_te, scores),
                    "auroc": auroc(view.y_te, scores),
                    "fpr_goodware": float((y_pred[gw] == 1).mean()),
                    "recall_rw": float((y_pred[~gw] == 1).mean()),
                })
        logger.info("  M3 filter=%-10s n_cols=%d", filt, n_kept)
    df = pd.DataFrame(rows)
    ResultsWriter.write_summary(df, out_path)
    return df


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["m1", "m3", "summary", "all"], default="all")
    parser.add_argument("--filters", nargs="+", default=FILTERS)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--locked", type=Path, default=Path("configs/locked.yaml"))
    args = parser.parse_args(argv)

    locked = yaml.safe_load(open(args.locked))
    view = ViewLoader().load(COMBINED_VIEW)
    blocks = combined_blocks(view.cols)
    k = sum(locked[p]["k"] for p in COMBINED_PARTS)
    logger.info("combined4: %d columns, top-k budget = sum of locked k = %d", view.X_tr.shape[1], k)

    m1_path = Path("results/p6/p65_combined4_m1.csv")
    m3_path = Path("results/m3_posthoc/p65_combined4.csv")

    m1 = m3 = None
    if args.stage in ("m1", "all"):
        m1 = run_m1(view, blocks, locked, k, args.filters, args.seeds, args.n_jobs, m1_path)
    if args.stage in ("m3", "all"):
        m3 = run_m3(view, blocks, locked, k, args.filters, args.seeds, m3_path)
        record(
            name="p65_combined4",
            purpose=(
                "Evaluate the stacked four-view representation on the test set under the locked "
                "per-view MFS parameters, to see whether filtering still matters and whether "
                "stacking narrows the M1->M3 gap."
            ),
            config_used={"view": COMBINED_VIEW, "filters": args.filters, "topk_budget": k,
                         "seeds": args.seeds, "locked_params": load_locked()},
            outputs=[str(m3_path)],
            notes="MFS applied per sub-view block with that block's locked m; dense blocks scaled "
                  "with BlockMaxAbsScaler (sparse-safe stand-in for MinMaxScaler).",
        )
    if args.stage == "summary":
        m1, m3 = pd.read_csv(m1_path), pd.read_csv(m3_path)

    if m1 is not None and m3 is not None:
        s1 = m1[m1["mcc"].notna()].groupby(["filter", "model"])[["mcc", "auroc"]].median().add_prefix("m1_")
        s3 = m3.groupby(["filter", "model"])[["mcc", "auroc", "fpr_goodware", "recall_rw"]].median().add_prefix("m3_")
        nc = m3.groupby(["filter", "model"])["n_cols_kept"].first()
        summary = pd.concat([nc, s1, s3], axis=1).reset_index()
        summary["gap_mcc"] = (summary["m1_mcc"] - summary["m3_mcc"]).round(4)
        pd.set_option("display.width", 220)
        print("\n=== P6.5 combined4 ===")
        print(summary.round(3).to_string(index=False))
        ResultsWriter.write_summary(summary, Path("results/p6/p65_combined4_summary.csv"))


if __name__ == "__main__":
    main()
