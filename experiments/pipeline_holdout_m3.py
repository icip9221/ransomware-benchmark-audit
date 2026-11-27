"""pipeline_holdout_m3.py — THE real final holdout evaluation (M3).

Trains on the train split (25 RW families) and evaluates on the real,
disjoint 15-family test split (518 samples).

**What "trains on the train split" means here, precisely** (audit B7): the
2157 train rows are divided 85/15 by ``train_test_split(test_size=0.15,
random_state=0, stratify=y_tr)``. Selector, scaler and classifier are fit on
the **1833-row fit split only**; the remaining **324 rows** are held back to
choose the FPR@1% operating threshold. The full 2157 rows are never fit on.
``experiments/rq2_holdout_full_train_refit.py`` measures the sensitivity to that
choice (median MCC changes by about -0.003).

This is the only script that reads X_test for **primary** model evaluation
(besides the diagnostic-only ColumnTaxonomy/OracleASelector uses in E1/E2),
and it runs exactly once by design. It is NOT the only script that reads the
test set overall: nine Phase 6/7 post-hoc analyses re-fit and re-score on it
and are registered in ``results/m3_posthoc/manifest.json``, and a further
group of scripts re-reads the saved predictions written here. See the audit
reports for the full query inventory.

Design guarantees:

- Requires --i-am-sure; refuses to run without it.
- Reads m/tau/delta/k ONLY from configs/locked.yaml (never re-derives
  them from data — the study protocol Sec 4.6 rule 3).
- Writes results/m3_manifest.json with a UTC timestamp and the current
  git commit hash, per Sec 4.6 rule 4 ("record the date, time and commit hash").

Outputs:
- results/m3_results.csv — one row per (view, filter, model, seed):
  mcc, f1_rw, aupr, auroc, tpr_at_fpr1, fpr_at_thr, n_cols_kept.
- results/m3_predictions.csv — one row per (view, filter, model, seed,
  test sample): true label, predicted label, score, family. Feeds E6's
  per-family recall breakdown without needing to refit anything.
- results/m3_manifest.json — timestamp, git commit, locked config used,
  command line.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.metrics import (
    aupr,
    auroc,
    decision_scores,
    f1_rw,
    fpr,
    mcc,
    select_threshold_at_fpr,
    tpr_at_fpr,
)
from effdim.models import (
    MODEL_NAMES,
    SEEDED_MODELS,
    cast_for_model,
    make_model,
    make_preprocessing_pipeline,
)

logger = logging.getLogger(__name__)

MAIN_FILTERS = ["none", "df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]
REPO_ROOT = Path(__file__).resolve().parent.parent


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
        return out.decode().strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not determine git commit hash: %s", exc)
        return "unknown"


def _run_view(
    view_name: str,
    locked: dict,
    seeds: list[int],
    val_size: float,
    val_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    view = ViewLoader().load(view_name)
    X_tr, y_tr, fam_tr = view.X_tr, view.y_tr, view.fam_tr
    X_te, y_te, fam_te, ids_te = view.X_te, view.y_te, view.fam_te, view.ids_te

    fit_idx, val_idx = train_test_split(
        np.arange(len(y_tr)), test_size=val_size, random_state=val_seed, stratify=y_tr
    )

    params = locked[view_name]
    mfs_params = {"m": params["m"], "tau": params["tau"], "delta": params["delta"]}
    k = params["k"]

    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for filter_name in MAIN_FILTERS:
        # legacy_order=True: the primary M3 (commit b024d2b) ran with the Phase 3-6
        # scaler -> selector order; this script keeps that order so a re-run would
        # reproduce it. Phase 7 analyses use the corrected order explicitly.
        prep = make_preprocessing_pipeline(
            view_name, filter_name, k=k, seed=0, mfs_params=mfs_params, legacy_order=True
        )
        if prep is None:
            X_fit, X_val, X_test = X_tr[fit_idx], X_tr[val_idx], X_te
            n_kept = X_tr.shape[1]
        else:
            fit_params: dict[str, Any] = {}
            if filter_name == "mfs":
                fit_params["selector__family"] = fam_tr[fit_idx]
            elif filter_name == "oracle_a":
                # Sanctioned here: this IS M3, the one place allowed to read the
                # real X_test, and this script runs exactly once by design.
                fit_params["selector__oracle_X_ref"] = X_te
            prep.fit(X_tr[fit_idx], y_tr[fit_idx], **fit_params)
            X_fit = prep.transform(X_tr[fit_idx])
            X_val = prep.transform(X_tr[val_idx])
            X_test = prep.transform(X_te)
            n_kept = int(prep.named_steps["selector"].mask_.sum()) if "selector" in prep.named_steps else X_tr.shape[1]

        if n_kept == 0:
            logger.warning("view=%s filter=%s: selector kept 0 columns, skipping", view_name, filter_name)
            continue

        for model_name in MODEL_NAMES:
            model_seeds = seeds if model_name in SEEDED_MODELS else [0]
            for seed in model_seeds:
                X_fit_c = cast_for_model(X_fit, model_name)
                X_val_c = cast_for_model(X_val, model_name)
                X_test_c = cast_for_model(X_test, model_name)

                clf = make_model(model_name, seed=seed)
                clf.fit(X_fit_c, y_tr[fit_idx])

                scores_val = decision_scores(clf, X_val_c)
                threshold = select_threshold_at_fpr(y_tr[val_idx], scores_val, target_fpr=0.01)

                scores_test = decision_scores(clf, X_test_c)
                y_pred = clf.predict(X_test_c)

                metric_rows.append(
                    {
                        "view": view_name, "filter": filter_name, "model": model_name, "seed": seed,
                        "n_cols_kept": n_kept, "n_test": len(y_te),
                        "mcc": mcc(y_te, y_pred),
                        "f1_rw": f1_rw(y_te, y_pred),
                        "aupr": aupr(y_te, scores_test),
                        "auroc": auroc(y_te, scores_test),
                        "tpr_at_fpr1": tpr_at_fpr(y_te, scores_test, threshold),
                        "fpr_at_thr": fpr(y_te, scores_test, threshold),
                    }
                )
                for i in range(len(y_te)):
                    pred_rows.append(
                        {
                            "view": view_name, "filter": filter_name, "model": model_name, "seed": seed,
                            "id": int(ids_te[i]), "family": int(fam_te[i]),
                            "y_true": int(y_te[i]), "y_pred": int(y_pred[i]),
                            "score": float(scores_test[i]),
                        }
                    )
        logger.info("  filter=%-9s done (n_kept=%d)", filter_name, n_kept)

    return metric_rows, pred_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--seeds", type=int, default=10, help="# seeds for randomized models (rf, lightgbm)")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--val-seed", type=int, default=0)
    parser.add_argument("--locked", type=Path, default=Path("configs/locked.yaml"))
    parser.add_argument(
        "--i-am-sure",
        action="store_true",
        help="Required. M3 reads the real test set and is meant to run exactly once.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not args.i_am_sure:
        logger.error(
            "Refusing to run: M3 reads the real test set and must be run deliberately, exactly once. "
            "Pass --i-am-sure to proceed."
        )
        sys.exit(1)

    if not args.locked.exists():
        logger.error("Locked config %s not found — run pipeline_lock_params.py first.", args.locked)
        sys.exit(1)
    with open(args.locked) as f:
        locked = yaml.safe_load(f)

    missing = [v for v in args.views if v not in locked]
    if missing:
        logger.error("No locked params for view(s) %s in %s", missing, args.locked)
        sys.exit(1)

    timestamp = datetime.now(timezone.utc).isoformat()
    commit_hash = _git_commit_hash()
    logger.warning(
        "Running M3 (the real holdout) at %s, commit %s — this should happen exactly once.",
        timestamp, commit_hash,
    )

    all_metric_rows: list[dict[str, Any]] = []
    all_pred_rows: list[dict[str, Any]] = []
    for view_name in args.views:
        logger.info("M3: view '%s'", view_name)
        metric_rows, pred_rows = _run_view(view_name, locked, list(range(args.seeds)), args.val_size, args.val_seed)
        all_metric_rows.extend(metric_rows)
        all_pred_rows.extend(pred_rows)

    metrics_df = pd.DataFrame(all_metric_rows)
    preds_df = pd.DataFrame(all_pred_rows)
    ResultsWriter.write_summary(metrics_df, Path("results/m3_results.csv"))
    ResultsWriter.write_summary(preds_df, Path("results/m3_predictions.csv"))

    manifest = {
        "timestamp_utc": timestamp,
        "git_commit": commit_hash,
        "views": args.views,
        "seeds": args.seeds,
        "val_size": args.val_size,
        "val_seed": args.val_seed,
        "locked_params": locked,
        "n_metric_rows": len(metrics_df),
        "n_prediction_rows": len(preds_df),
        "command_line": " ".join(sys.argv),
    }
    manifest_path = Path("results/m3_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote M3 manifest to %s", manifest_path)

    summary = metrics_df.groupby(["view", "filter", "model"])["mcc"].median().reset_index()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
