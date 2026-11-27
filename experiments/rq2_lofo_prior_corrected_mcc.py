"""P6.1 control — re-run M1 (filter='none') to get a prior-corrected MCC per fold.

The M1 fold and the M3 test set have inverted class balance (M1 fold:
~227 GW + ~41 RW, RW ~15%; M3: 133 GW + 385 RW, RW 74.3%). MCC depends on
the prior, so part of the M1->M3 MCC gap may be bookkeeping rather than a
real drop in discrimination.

This script recomputes each M1 fold's MCC with sample weights that make
the effective ransomware share equal M3's 74.3%:

    w_rw = 0.7432 / n_rw      w_gw = 0.2568 / n_gw

so total RW weight is 0.7432 and total GW weight 0.2568 in every fold,
regardless of its actual composition.

It re-fits rather than reusing results/e3 because MCC-with-weights needs
per-sample predictions, which the E3 logs do not store. Everything else
(splits, seeds, locked hyperparameters, preprocessing) is identical to
experiments/pipeline_lofo_m1.py, and the script re-emits the unweighted MCC
too, so the run doubles as a reproducibility check against the committed
E3 numbers — verify with --check-against.

Train data only: M1 never touches the real test set.

Output: results/p6/p61_m1_prior_mcc.csv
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
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import matthews_corrcoef

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import LofoSplitter
from effdim.models import MODEL_NAMES, SEEDED_MODELS, cast_for_model, make_model
from experiments.pipeline_lofo_m1 import _prepare_fold

logger = logging.getLogger(__name__)

# M3's ransomware share: 385 / 518.
TARGET_RW_SHARE = 385 / 518


def _prior_weights(y: np.ndarray, target_rw_share: float = TARGET_RW_SHARE) -> np.ndarray:
    """Per-sample weights making the effective RW share equal ``target_rw_share``."""
    y = np.asarray(y)
    n_rw = int((y == 1).sum())
    n_gw = int((y == 0).sum())
    w = np.zeros(len(y), dtype=float)
    if n_rw:
        w[y == 1] = target_rw_share / n_rw
    if n_gw:
        w[y == 0] = (1.0 - target_rw_share) / n_gw
    return w


def _run_fold(
    view: ViewData,
    view_name: str,
    held_family: int,
    gw_fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    models_and_seeds: list[tuple[str, int]],
    val_size: float,
) -> list[dict[str, Any]]:
    base = {"view": view_name, "filter": "none", "held_family": held_family, "gw_fold": gw_fold}
    try:
        X_fit, y_fit, _X_val, _y_val, X_test, y_test, n_kept = _prepare_fold(
            view, view_name, "none", train_idx, test_idx, k=0, mfs_params={}, val_size=val_size
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("fold prep failed (%s, family=%s, gw_fold=%s): %s", view_name, held_family, gw_fold, exc)
        return [
            {**base, "model": m, "seed": s, "mcc": float("nan"), "mcc_prior_corrected": float("nan")}
            for m, s in models_and_seeds
        ]

    weights = _prior_weights(y_test)
    n_rw = int((y_test == 1).sum())
    n_gw = int((y_test == 0).sum())

    rows = []
    for model_name, seed in models_and_seeds:
        try:
            clf = make_model(model_name, seed=seed)
            clf.fit(cast_for_model(X_fit, model_name), y_fit)
            y_pred = clf.predict(cast_for_model(X_test, model_name))
            rows.append(
                {
                    **base, "model": model_name, "seed": seed,
                    "n_cols_kept": n_kept, "n_rw": n_rw, "n_gw": n_gw,
                    "mcc": float(matthews_corrcoef(y_test, y_pred)),
                    "mcc_prior_corrected": float(matthews_corrcoef(y_test, y_pred, sample_weight=weights)),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("round failed (%s/%s seed=%s): %s", view_name, model_name, seed, exc)
            rows.append(
                {**base, "model": model_name, "seed": seed, "n_cols_kept": n_kept,
                 "n_rw": n_rw, "n_gw": n_gw, "mcc": float("nan"), "mcc_prior_corrected": float("nan")}
            )
    return rows


def check_against_e3(df: pd.DataFrame, e3_dir: Path) -> bool:
    """Confirm the re-run reproduces the committed E3 MCC values to 3 decimals."""
    ok = True
    for (view, model), g in df.groupby(["view", "model"]):
        path = e3_dir / f"{view}_none_{model}.csv"
        if not path.exists():
            logger.warning("no E3 file to check against: %s", path)
            continue
        ref = pd.read_csv(path)
        ref = ref[ref["mcc"].notna()]
        new_med = round(float(g["mcc"].median()), 3)
        ref_med = round(float(ref["mcc"].median()), 3)
        status = "OK " if new_med == ref_med else "MISMATCH"
        if new_med != ref_med:
            ok = False
        logger.info("%s %s/%s: rerun median MCC=%.3f vs committed E3=%.3f", status, view, model, new_med, ref_med)
    return ok


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--out", type=Path, default=Path("results/p6/p61_m1_prior_mcc.csv"))
    args = parser.parse_args(argv)

    loader = ViewLoader()
    all_rows: list[dict[str, Any]] = []
    for view_name in args.views:
        logger.info("P6.1 prior-corrected M1: view '%s'", view_name)
        view = loader.load(view_name)
        rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
        models_and_seeds = [
            (m, s)
            for m in args.models
            for s in ([0] if m not in SEEDED_MODELS else list(range(args.seeds)))
        ]
        fold_results = Parallel(n_jobs=args.n_jobs)(
            delayed(_run_fold)(view, view_name, hf, gf, tr, te, models_and_seeds, args.val_size)
            for (hf, gf, tr, te) in rounds
        )
        rows = [r for fr in fold_results for r in fr]
        all_rows.extend(rows)
        df_v = pd.DataFrame(rows)
        summary = df_v.groupby("model")[["mcc", "mcc_prior_corrected"]].median().round(3)
        logger.info("  %s medians:\n%s", view_name, summary.to_string())

    df = pd.DataFrame(all_rows)
    ResultsWriter.write_summary(df, args.out)

    logger.info("--- reproducibility check against committed E3 ---")
    ok = check_against_e3(df, args.e3_dir)
    if not ok:
        logger.error("Re-run does NOT reproduce committed E3 MCC to 3 decimals — stopping per Phase 6 rule 2.")
        sys.exit(2)
    logger.info("Re-run reproduces committed E3 MCC to 3 decimals for every (view, model).")


if __name__ == "__main__":
    main()
