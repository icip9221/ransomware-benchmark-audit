"""E3 — Filters x models on M1 (LOFO) (RQ3, main experiment).

Grid: {views} x {filters} x {models} x {125 LOFO rounds} x {seeds, for
randomized models only}. Results append to
``results/e3/<view>_<filter>_<model>.csv`` (one row per fold x seed), true
append — never overwritten, never rewritten.

Per-fold work is split into two phases so preprocessing is paid once, not
once per (model, seed):
1. ``_prepare_fold``: fit_idx/val_idx split + scaler/selector, fit ONCE
   per (view, filter, fold) with a fixed internal seed — selector choice
   depends only on the fold's data, never on which classifier or
   classifier-seed follows (see effdim.models.make_preprocessing_pipeline
   docstring for why sharing this also fixes a correctness issue, not
   just a performance one).
2. ``_fit_and_score``: for each (model, seed), fit only the classifier on
   the already-transformed features and score.

Leakage boundaries (the study protocol Sec 4.6):
- The selector/scaler fits on the fold's train-only portion (fit_idx,
  itself carved from train_idx); the fold's held-out test_idx is
  transformed and scored only after fit(), never fit on.
- MFSSelector's `family` fit_param is restricted to fit_idx's rows.
- OracleASelector gets the round's OWN held-out fold (test_idx, drawn
  from X_tr) as its reference under M1 — never the real X_test. Only
  pipeline_holdout_m3.py (Phase 5, --i-am-sure-gated) may pass the real X_test.
- The FPR@1% decision threshold is chosen on val_idx, never on test_idx.

Design decisions flagged for confirmation (see Phase 3 report):
- Internal validation split is a plain stratified 85/15 split of the
  fold's train_idx (fixed seed=0), not "1 extra held-out family + 1
  goodware fold" as literally described in Sec 4.4 rule 4 — simpler, and
  still never touches test_idx.
- LightGBM trains its fixed 500 rounds without early stopping (no
  internal-validation-aware Pipeline plumbing implemented) — a
  simplification vs. the "early stopping on internal validation" in Sec
  4.3. It also needs float64 input (effdim.models.cast_for_model) since
  its sklearn API rejects sparse int8 outright.
- Top-k filters' k is a flat CLI default here (Phase 3 wiring); Phase 4's
  pipeline_lock_params.py will set it from the MFS config chosen on M1.
- A fold whose selector keeps 0 columns (observed only in synthetic
  testing so far, not in real M1 folds — see Phase 3 report) is recorded
  as failed rows (NaN metrics, `error` message) for every model/seed in
  that fold rather than crashing the whole grid.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from effdim.experiment import Experiment, ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import LofoSplitter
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
    FILTER_NAMES,
    MODEL_NAMES,
    SEEDED_MODELS,
    cast_for_model,
    make_model,
    make_preprocessing_pipeline,
)

logger = logging.getLogger(__name__)

PREP_SEED = 0  # fixed: selector/scaler choice must not vary with classifier seed


def _prepare_fold(
    view: ViewData,
    view_name: str,
    filter_name: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    mfs_params: dict,
    val_size: float,
    legacy_order: bool = False,
):
    """Fit_idx/val_idx split + selector/scaler, once per (view, filter, fold).

    Returns (X_fit, y_fit, X_val, y_val, X_test, y_test, n_cols_kept).
    Raises if the selector keeps 0 columns.
    """
    X, y, fam = view.X_tr, view.y_tr, view.fam_tr

    fit_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, random_state=PREP_SEED, stratify=y[train_idx]
    )

    prep = make_preprocessing_pipeline(
        view_name, filter_name, k=k, seed=PREP_SEED, mfs_params=mfs_params, legacy_order=legacy_order
    )

    if prep is None:
        X_fit, X_val, X_test = X[fit_idx], X[val_idx], X[test_idx]
        n_kept = X.shape[1]
    else:
        fit_params: dict[str, Any] = {}
        if filter_name == "mfs":
            fit_params["selector__family"] = fam[fit_idx]
        elif filter_name == "oracle_a":
            fit_params["selector__oracle_X_ref"] = X[test_idx]

        prep.fit(X[fit_idx], y[fit_idx], **fit_params)
        X_fit = prep.transform(X[fit_idx])
        X_val = prep.transform(X[val_idx])
        X_test = prep.transform(X[test_idx])
        n_kept = int(prep.named_steps["selector"].mask_.sum()) if "selector" in prep.named_steps else X.shape[1]

    if n_kept == 0:
        raise ValueError("selector kept 0 columns")

    return X_fit, y[fit_idx], X_val, y[val_idx], X_test, y[test_idx], n_kept


def _fit_and_score(X_fit, y_fit, X_val, y_val, X_test, y_test, model_name: str, seed: int) -> dict[str, Any]:
    X_fit_c = cast_for_model(X_fit, model_name)
    X_val_c = cast_for_model(X_val, model_name)
    X_test_c = cast_for_model(X_test, model_name)

    clf = make_model(model_name, seed=seed)
    clf.fit(X_fit_c, y_fit)

    scores_val = decision_scores(clf, X_val_c)
    threshold = select_threshold_at_fpr(y_val, scores_val, target_fpr=0.01)

    scores_test = decision_scores(clf, X_test_c)
    y_pred_test = clf.predict(X_test_c)

    return {
        "mcc": mcc(y_test, y_pred_test),
        "f1_rw": f1_rw(y_test, y_pred_test),
        "aupr": aupr(y_test, scores_test),
        "auroc": auroc(y_test, scores_test),
        "tpr_at_fpr1": tpr_at_fpr(y_test, scores_test, threshold),
        "fpr_at_thr": fpr(y_test, scores_test, threshold),
        "error": "",
    }


_FAILED_METRICS = {
    "mcc": float("nan"), "f1_rw": float("nan"), "aupr": float("nan"),
    "auroc": float("nan"), "tpr_at_fpr1": float("nan"), "fpr_at_thr": float("nan"),
}


def _run_fold(
    view: ViewData,
    view_name: str,
    filter_name: str,
    held_family: int,
    gw_fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    mfs_params: dict,
    val_size: float,
    models_and_seeds: list[tuple[str, int]],
    filter_tag: str | None = None,
    legacy_order: bool = False,
) -> list[dict[str, Any]]:
    """``filter_name`` picks the selector logic (e.g. always "mfs"); ``filter_tag``
    is what gets recorded/used for output filenames — lets an MFS m-sweep
    report each m as its own tag ("mfs_m1", "mfs_m3", ...) while still
    reusing the same MFSSelector code path."""
    base = {
        "view": view_name, "filter": filter_tag or filter_name,
        "held_family": held_family, "gw_fold": gw_fold, "n_test": len(test_idx),
    }
    try:
        X_fit, y_fit, X_val, y_val, X_test, y_test, n_kept = _prepare_fold(
            view, view_name, filter_name, train_idx, test_idx, k, mfs_params, val_size, legacy_order
        )
    except Exception as exc:  # noqa: BLE001 - one bad fold must not kill a multi-hour grid
        logger.warning(
            "Fold prep failed (view=%s filter=%s held_family=%s gw_fold=%s): %s",
            view_name, filter_name, held_family, gw_fold, exc,
        )
        return [
            {**base, "model": m, "seed": s, "n_cols_kept": 0, **_FAILED_METRICS, "error": str(exc)}
            for m, s in models_and_seeds
        ]

    rows = []
    for model_name, seed in models_and_seeds:
        try:
            metrics = _fit_and_score(X_fit, y_fit, X_val, y_val, X_test, y_test, model_name, seed)
            rows.append({**base, "model": model_name, "seed": seed, "n_cols_kept": n_kept, **metrics})
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Round failed (view=%s filter=%s model=%s held_family=%s gw_fold=%s seed=%s): %s",
                view_name, filter_name, model_name, held_family, gw_fold, seed, exc,
            )
            rows.append(
                {**base, "model": model_name, "seed": seed, "n_cols_kept": n_kept, **_FAILED_METRICS, "error": str(exc)}
            )
    return rows


class E3FiltersLofoExperiment(Experiment):
    name = "e3_filters_lofo"

    def build_arg_parser(self) -> argparse.ArgumentParser:
        parser = super().build_arg_parser()
        parser.add_argument("--filters", nargs="+", default=list(FILTER_NAMES))
        parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
        parser.add_argument("--seeds", type=int, default=10, help="# seeds for randomized models (rf, lightgbm)")
        parser.add_argument("--n-jobs", type=int, default=1)
        parser.add_argument(
            "--k", type=int, default=50,
            help="Column budget for top-k filters (Phase 3 default; Phase 4 locks this from MFS)",
        )
        parser.add_argument("--val-size", type=float, default=0.15)
        parser.add_argument("--mfs-m", type=int, default=3)
        parser.add_argument(
            "--mfs-m-grid", type=int, nargs="+", default=None,
            help="Sweep multiple m values for the 'mfs' filter (E4); each becomes its own "
                 "output tag mfs_m{m}. Overrides --mfs-m when given.",
        )
        parser.add_argument(
            "--legacy-order", action="store_true",
            help="Phase 3-6 step order (scaler -> selector). Default since Phase 7 (audit B4) is "
                 "selector -> scaler. Use this flag only to reproduce pre-Phase-7 numbers.",
        )
        parser.add_argument(
            "--tag-suffix", default="",
            help="Appended to every output filter tag (e.g. '_selfirst'), so a re-run under a changed "
                 "pipeline never appends into the original results/e3/<view>_<filter>_<model>.csv logs.",
        )
        parser.add_argument("--mfs-tau", type=float, default=0.1)
        parser.add_argument("--mfs-delta", type=float, default=0.05)
        parser.add_argument(
            "--mfs-delta-mode", choices=["absolute", "per_family", "off"], default="absolute",
            help="Goodware clause of MFS (audit B5). 'absolute' is the locked/proposal formula; "
                 "'per_family' only rescues columns also present in >=1 RW family; 'off' = pure FS. "
                 "Non-default modes get their own output tag mfs_<mode>.",
        )
        parser.add_argument(
            "--mfs-delta-grid", type=float, nargs="+", default=None,
            help="Sweep multiple delta values for 'mfs' (the goodware-DF escape clause); each "
                 "becomes its own output tag mfs_d{delta}. Use a value > 1 to disable the clause "
                 "entirely and get pure family support. Overrides --mfs-delta when given.",
        )
        return parser

    @staticmethod
    def _expand_filter_specs(filters: list[str], args: argparse.Namespace) -> list[tuple[str, str, dict | None]]:
        """Expand the requested filter names into (filter_tag, filter_name, mfs_params) triples.

        'mfs' expands into one entry per --mfs-m-grid value (E4's m-sweep),
        each tagged "mfs_m{m}" but sharing the same MFSSelector code path.
        """
        specs: list[tuple[str, str, dict | None]] = []
        for f in filters:
            if f == "mfs" and getattr(args, "mfs_delta_grid", None):
                for d in args.mfs_delta_grid:
                    params = {"m": args.mfs_m, "tau": args.mfs_tau, "delta": d}
                    specs.append((f"mfs_d{d}", "mfs", params))
            elif f == "mfs" and args.mfs_m_grid:
                for m in args.mfs_m_grid:
                    params = {"m": m, "tau": args.mfs_tau, "delta": args.mfs_delta}
                    specs.append((f"mfs_m{m}", "mfs", params))
            elif f == "mfs":
                mode = getattr(args, "mfs_delta_mode", "absolute")
                params = {"m": args.mfs_m, "tau": args.mfs_tau, "delta": args.mfs_delta, "delta_mode": mode}
                specs.append(("mfs" if mode == "absolute" else f"mfs_{mode}", "mfs", params))
            else:
                specs.append((f, f, None))
        return specs

    def run(self, args: argparse.Namespace) -> None:
        loader = ViewLoader()
        views_to_run = args.views[:1] if args.dry_run else args.views
        n_gw_folds = 2 if args.dry_run else 5
        max_rounds = 2 if args.dry_run else None
        filter_specs = [(tag + args.tag_suffix, name, params) for tag, name, params in self._expand_filter_specs(args.filters, args)]

        for view_name in views_to_run:
            logger.info("E3: view '%s'", view_name)
            view = loader.load(view_name)
            rounds = list(LofoSplitter(n_gw_folds=n_gw_folds, seed=0).split(view.y_tr, view.fam_tr))
            if max_rounds:
                rounds = rounds[:max_rounds]

            for filter_tag, filter_name, mfs_params in filter_specs:
                models_and_seeds = [
                    (m, s)
                    for m in args.models
                    for s in ([0] if (args.dry_run or m not in SEEDED_MODELS) else list(range(args.seeds)))
                ]
                tasks = [
                    delayed(_run_fold)(
                        view, view_name, filter_name, held_family, gw_fold, train_idx, test_idx,
                        args.k, mfs_params, args.val_size, models_and_seeds, filter_tag,
                        args.legacy_order,
                    )
                    for (held_family, gw_fold, train_idx, test_idx) in rounds
                ]
                fold_results = Parallel(n_jobs=args.n_jobs)(tasks)
                all_rows = [row for fold_rows in fold_results for row in fold_rows]

                # One row per (fold, seed) appended to its own per-model file,
                # matching the study protocol Sec 5's results/e3/<view>_<filter>_<model>.csv
                # naming — even though the fold's preprocessing above is computed
                # once and shared across models for speed/correctness (see module docstring).
                for row in all_rows:
                    out_path = Path(f"results/e3/{view_name}_{filter_tag}_{row['model']}.csv")
                    ResultsWriter.append_row(row, out_path)

                n_failed = sum(1 for r in all_rows if r["error"] != "")
                by_model_mcc = {
                    m: [r["mcc"] for r in all_rows if r["model"] == m and r["error"] == ""]
                    for m in args.models
                }
                summary = ", ".join(
                    f"{m}={np.median(v):.3f}" if v else f"{m}=n/a" for m, v in by_model_mcc.items()
                )
                logger.info(
                    "  filter=%-9s: %d rows (%d failed) — median MCC by model: %s",
                    filter_tag, len(all_rows), n_failed, summary,
                )


if __name__ == "__main__":
    E3FiltersLofoExperiment().main()
