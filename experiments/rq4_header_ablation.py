"""P6.2 — Is `header + RandomForest` winning on shortcuts?

header+rf reaches MCC 0.962 on M3 and 95-100% recall on all 15 unseen test
families — suspiciously strong for a "generalizes to new families" claim, given
that the exploratory data analysis flags header as carrying a 32/64-bit architecture
skew between the train and test collection batches, plus two shortcuts that
survive into test (`RESOURCE_Size`, `MajorImageVersion`).

The test is an ablation with column groups fixed IN ADVANCE from the audit, not
from importance scores (importance is reported alongside, but never used to
decide what to drop — otherwise the ablation would just be removing whatever the
model liked):

  ARCH      architecture / build-target fields that the audit showed flip
            direction between the two collection batches
  SURVIVOR  the two shortcut columns the audit found still alive on test
  BOTH      ARCH union SURVIVOR

The study protocol allows extending ARCH with columns having
mcc_train > 0.3 and mcc_test_fixed <= 0, but computing mcc_test_fixed requires
the test labels, so that condition is dropped and only the explicit list is
used — a train-side-only definition.

Each configuration is evaluated on M1 (125 LOFO folds, rf + lightgbm, locked
seeds) and once on M3 under the Phase 6 post-hoc manifest rules.

Outputs:
  results/p6/p62_header_rf_importance.csv       top-15 by permutation importance
  results/p6/p62_header_ablation_m1.csv         per-fold M1 rows
  results/m3_posthoc/p62_header_ablation.csv    M3 rows (post-hoc, registered)
  results/p6/p62_header_ablation_summary.csv    the paper table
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split

from effdim.experiment import ResultsWriter
from effdim.load import ViewData, ViewLoader
from effdim.lofo import LofoSplitter
from effdim.metrics import decision_scores
from effdim.models import SEEDED_MODELS, cast_for_model, make_model
from effdim.posthoc import load_locked, record
from experiments.pipeline_lofo_m1 import PREP_SEED, _prepare_fold

logger = logging.getLogger(__name__)

VIEW = "header"
MODELS = ["rf", "lightgbm"]

# Fixed in advance from the exploratory data analysis — never derived from importance.
ARCH = [
    "Machine", "Magic", "SizeOfOptionalHeader",
    "MajorOperatingSystemVersion", "MinorOperatingSystemVersion",
    "MajorSubsystemVersion", "MinorSubsystemVersion",
    "BaseOfData", "ImageBase",
]
SURVIVOR = ["RESOURCE_Size", "MajorImageVersion"]

CONFIGS: dict[str, list[str]] = {
    "full": [],
    "minus_ARCH": ARCH,
    "minus_SURVIVOR": SURVIVOR,
    "minus_BOTH": ARCH + SURVIVOR,
}


def drop_columns(view: ViewData, drop: list[str]) -> ViewData:
    if not drop:
        return view
    keep = np.array([c not in set(drop) for c in view.cols])
    missing = set(drop) - set(view.cols.tolist())
    if missing:
        raise ValueError(f"columns to drop not present in view '{view.name}': {sorted(missing)}")
    return ViewData(
        name=view.name, X_tr=view.X_tr[:, keep], X_te=view.X_te[:, keep],
        y_tr=view.y_tr, y_te=view.y_te, fam_tr=view.fam_tr, fam_te=view.fam_te,
        cols=view.cols[keep], ids_tr=view.ids_tr, ids_te=view.ids_te,
    )


# --------------------------------------------------------------------------- importance


def run_importance(view: ViewData, out_path: Path, n_repeats: int = 20, seed: int = 0) -> None:
    """Permutation (on an internal val split), impurity, and mean |SHAP| importance."""
    fit_idx, val_idx = train_test_split(
        np.arange(len(view.y_tr)), test_size=0.15, random_state=PREP_SEED, stratify=view.y_tr
    )
    X_fit, y_fit = view.X_tr[fit_idx], view.y_tr[fit_idx]
    X_val, y_val = view.X_tr[val_idx], view.y_tr[val_idx]

    clf = make_model("rf", seed=seed)
    clf.fit(X_fit, y_fit)

    perm = permutation_importance(
        clf, X_val, y_val, n_repeats=n_repeats, random_state=seed, scoring="matthews_corrcoef", n_jobs=1
    )
    table = pd.DataFrame(
        {
            "column": view.cols,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
            "impurity_importance": clf.feature_importances_,
        }
    )

    try:
        import shap

        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_fit, check_additivity=False)
        arr = np.asarray(sv)
        # shap returns (n, p) or (n, p, n_classes) depending on version/model
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        table["mean_abs_shap"] = np.abs(arr).mean(axis=0)
        logger.info("SHAP available — mean |SHAP| included")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SHAP unavailable or failed (%s) — column omitted", exc)
        table["mean_abs_shap"] = np.nan

    table["in_ARCH"] = table["column"].isin(ARCH)
    table["in_SURVIVOR"] = table["column"].isin(SURVIVOR)
    table = table.sort_values("perm_importance_mean", ascending=False).head(15).reset_index(drop=True)

    pd.set_option("display.width", 200)
    print("=== P6.2 top-15 header+rf importance (permutation on internal val) ===")
    print(table.round(4).to_string(index=False))
    n_flagged = int(table["in_ARCH"].sum() + table["in_SURVIVOR"].sum())
    print(f"\naudit-flagged columns inside the top-15: {n_flagged}/15")
    ResultsWriter.write_summary(table, out_path)


# --------------------------------------------------------------------------- M1


def _m1_fold(
    view: ViewData, config_name: str, held_family: int, gw_fold: int,
    train_idx: np.ndarray, test_idx: np.ndarray, models_and_seeds: list[tuple[str, int]], val_size: float,
) -> list[dict[str, Any]]:
    base = {"config": config_name, "view": VIEW, "held_family": held_family, "gw_fold": gw_fold}
    try:
        X_fit, y_fit, _Xv, _yv, X_test, y_test, n_kept = _prepare_fold(
            view, VIEW, "none", train_idx, test_idx, k=0, mfs_params={}, val_size=val_size
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("fold prep failed (%s): %s", config_name, exc)
        return [{**base, "model": m, "seed": s, "mcc": np.nan, "auroc": np.nan} for m, s in models_and_seeds]

    rows = []
    for model_name, seed in models_and_seeds:
        clf = make_model(model_name, seed=seed)
        clf.fit(cast_for_model(X_fit, model_name), y_fit)
        Xt = cast_for_model(X_test, model_name)
        y_pred = clf.predict(Xt)
        scores = decision_scores(clf, Xt)
        rows.append(
            {
                **base, "model": model_name, "seed": seed, "n_cols": n_kept,
                "mcc": float(matthews_corrcoef(y_test, y_pred)),
                "auroc": float(roc_auc_score(y_test, scores)),
            }
        )
    return rows


def run_m1(views: dict[str, ViewData], seeds: int, n_jobs: int, val_size: float, out_path: Path) -> pd.DataFrame:
    all_rows: list[dict[str, Any]] = []
    for config_name, view in views.items():
        logger.info("P6.2 M1: config '%s' (%d columns)", config_name, view.X_tr.shape[1])
        rounds = list(LofoSplitter(n_gw_folds=5, seed=0).split(view.y_tr, view.fam_tr))
        models_and_seeds = [
            (m, s) for m in MODELS for s in ([0] if m not in SEEDED_MODELS else list(range(seeds)))
        ]
        res = Parallel(n_jobs=n_jobs)(
            delayed(_m1_fold)(view, config_name, hf, gf, tr, te, models_and_seeds, val_size)
            for (hf, gf, tr, te) in rounds
        )
        rows = [r for fr in res for r in fr]
        all_rows.extend(rows)
        med = pd.DataFrame(rows).groupby("model")[["mcc", "auroc"]].median().round(3)
        logger.info("  %s medians:\n%s", config_name, med.to_string())
    df = pd.DataFrame(all_rows)
    ResultsWriter.write_summary(df, out_path)
    return df


# --------------------------------------------------------------------------- M3


def run_m3(views: dict[str, ViewData], seeds: int, val_size: float, out_path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for config_name, view in views.items():
        logger.info("P6.2 M3: config '%s' (%d columns)", config_name, view.X_tr.shape[1])
        fit_idx, _val_idx = train_test_split(
            np.arange(len(view.y_tr)), test_size=val_size, random_state=PREP_SEED, stratify=view.y_tr
        )
        X_fit, y_fit = view.X_tr[fit_idx], view.y_tr[fit_idx]
        for model_name in MODELS:
            model_seeds = list(range(seeds)) if model_name in SEEDED_MODELS else [0]
            for seed in model_seeds:
                clf = make_model(model_name, seed=seed)
                clf.fit(cast_for_model(X_fit, model_name), y_fit)
                Xt = cast_for_model(view.X_te, model_name)
                y_pred = clf.predict(Xt)
                scores = decision_scores(clf, Xt)
                y_te = view.y_te
                gw = y_te == 0
                rows.append(
                    {
                        "config": config_name, "view": VIEW, "model": model_name, "seed": seed,
                        "n_cols": int(view.X_tr.shape[1]),
                        "mcc": float(matthews_corrcoef(y_te, y_pred)),
                        "auroc": float(roc_auc_score(y_te, scores)),
                        "fpr_goodware": float((y_pred[gw] == 1).mean()),
                        "recall_rw": float((y_pred[~gw] == 1).mean()),
                    }
                )
    df = pd.DataFrame(rows)
    ResultsWriter.write_summary(df, out_path)
    return df


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["importance", "m1", "m3", "summary", "all"], default="all",
        help="'summary' rebuilds the paper table from already-written M1/M3 CSVs without refitting",
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--val-size", type=float, default=0.15)
    args = parser.parse_args(argv)

    base_view = ViewLoader().load(VIEW)
    views = {name: drop_columns(base_view, drop) for name, drop in CONFIGS.items()}

    if args.stage in ("importance", "all"):
        run_importance(base_view, Path("results/p6/p62_header_rf_importance.csv"))

    m1 = m3 = None
    if args.stage == "summary":
        m1 = pd.read_csv("results/p6/p62_header_ablation_m1.csv")
        m3 = pd.read_csv("results/m3_posthoc/p62_header_ablation.csv")
    if args.stage in ("m1", "all"):
        m1 = run_m1(views, args.seeds, args.n_jobs, args.val_size, Path("results/p6/p62_header_ablation_m1.csv"))
    if args.stage in ("m3", "all"):
        m3_path = Path("results/m3_posthoc/p62_header_ablation.csv")
        m3 = run_m3(views, args.seeds, args.val_size, m3_path)
        record(
            name="p62_header_ablation",
            purpose=(
                "Ablate audit-flagged shortcut column groups (ARCH, SURVIVOR) from the header view "
                "and re-evaluate header+{rf,lightgbm} on the test set, to check whether header's "
                "strong M3 result depends on collection-batch artifacts. Column groups were fixed "
                "in advance from the exploratory data analysis, not chosen from importance or test scores."
            ),
            config_used={
                "view": VIEW, "models": MODELS, "filter": "none", "seeds": args.seeds,
                "ARCH": ARCH, "SURVIVOR": SURVIVOR,
                "locked_params": load_locked()[VIEW],
            },
            outputs=[str(m3_path)],
            notes="Models retrained on train only; test used once per configuration for scoring.",
        )

    if m1 is not None and m3 is not None:
        s1 = m1.groupby(["config", "model"])[["mcc", "auroc"]].median().add_prefix("m1_")
        s3 = m3.groupby(["config", "model"])[["mcc", "auroc", "fpr_goodware", "recall_rw"]].median().add_prefix("m3_")
        ncols = m3.groupby(["config", "model"])["n_cols"].first()
        summary = pd.concat([ncols, s1, s3], axis=1).reset_index()
        order = {k: i for i, k in enumerate(CONFIGS)}
        summary = summary.sort_values(["model", "config"], key=lambda s: s.map(order) if s.name == "config" else s)
        pd.set_option("display.width", 220)
        print("\n=== P6.2 ablation summary ===")
        print(summary.round(3).to_string(index=False))
        ResultsWriter.write_summary(summary, Path("results/p6/p62_header_ablation_summary.csv"))


if __name__ == "__main__":
    main()
