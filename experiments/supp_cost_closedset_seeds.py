"""P6.6 — the three tables the proposal asks for but Phase 1-5 never produced.

  closed_set  A random stratified 80/20 split of the train set, filter 'none'.
              This is the "literature-style" number: same families on both
              sides, no distribution shift at all. It exists only as a
              reference row, to show how far the family/batch-split numbers sit
              below what a conventional split would report on the same data.

  cost        Per (view, filter) at the locked budget: columns kept, reduction
              versus the full view, mean fit time per fold by model, predict
              time per 1000 samples, and serialized model size. With RQ3's
              accuracy claim refuted, cost is what is left to say about
              filtering — but it has to compare all filters honestly, not be
              arranged to favour MFS (L1-LR keeps fewer columns AND scores
              higher on 3 of 4 views).

  seed        For the two randomized models, how many seeds actually ran and
              how much MCC moves across them on M1. If the seed spread is
              comparable to the filter effects in P6.3, that is itself a
              caution about reading those effects.

Train-only throughout; the closed-set split is drawn from the train set and
never touches X_test.

Outputs: results/p6/p66_closed_set.csv, p66_cost.csv, p66_seed_stability.csv
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader
from effdim.metrics import auroc, decision_scores, f1_rw, mcc
from effdim.models import (
    FILTER_NAMES,
    MODEL_NAMES,
    SEEDED_MODELS,
    cast_for_model,
    make_model,
    make_preprocessing_pipeline,
)

logger = logging.getLogger(__name__)

VIEW_ORDER = ["header", "entropy", "imported_dll", "function_call"]
COST_FILTERS = [f for f in FILTER_NAMES if f != "oracle_a"]


def closed_set(views: list[str], seed: int = 0, test_size: float = 0.2) -> pd.DataFrame:
    """Random stratified 80/20 within train — the conventional, no-shift baseline."""
    rows = []
    loader = ViewLoader()
    for v in views:
        view = loader.load(v)
        idx = np.arange(len(view.y_tr))
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=view.y_tr)
        prep = make_preprocessing_pipeline(v, "none", k=0, seed=seed)
        X_tr, X_te = view.X_tr[tr], view.X_tr[te]
        if prep is not None:
            prep.fit(X_tr, view.y_tr[tr])
            X_tr, X_te = prep.transform(X_tr), prep.transform(X_te)
        for model in MODEL_NAMES:
            for s in ([0] if model not in SEEDED_MODELS else list(range(3))):
                clf = make_model(model, seed=s)
                clf.fit(cast_for_model(X_tr, model), view.y_tr[tr])
                Xt = cast_for_model(X_te, model)
                y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
                rows.append(
                    {
                        "view": v, "filter": "none", "model": model, "seed": s,
                        "split": "closed_set_random_80_20", "n_test": len(te),
                        "mcc": mcc(view.y_tr[te], y_pred),
                        "f1_rw": f1_rw(view.y_tr[te], y_pred),
                        "auroc": auroc(view.y_tr[te], scores),
                    }
                )
        logger.info("closed-set done: %s", v)
    return pd.DataFrame(rows)


def cost_table(views: list[str], locked: dict, n_repeat: int = 3, seed: int = 0) -> pd.DataFrame:
    """Columns kept, fit/predict time and model size for every filter at the locked budget."""
    rows = []
    loader = ViewLoader()
    for v in views:
        view = loader.load(v)
        k = locked[v]["k"]
        mfs_params = {kk: locked[v][kk] for kk in ("m", "tau", "delta")}
        n_full = view.X_tr.shape[1]
        idx = np.arange(len(view.y_tr))
        tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=view.y_tr)

        for filt in COST_FILTERS:
            prep = make_preprocessing_pipeline(v, filt, k=k, seed=seed, mfs_params=mfs_params)
            t0 = time.perf_counter()
            if prep is None:
                X_tr, X_te, n_kept = view.X_tr[tr], view.X_tr[te], n_full
            else:
                fit_params = {"selector__family": view.fam_tr[tr]} if filt == "mfs" else {}
                prep.fit(view.X_tr[tr], view.y_tr[tr], **fit_params)
                X_tr, X_te = prep.transform(view.X_tr[tr]), prep.transform(view.X_tr[te])
                n_kept = (int(prep.named_steps["selector"].mask_.sum())
                          if "selector" in prep.named_steps else n_full)
            select_s = time.perf_counter() - t0

            for model in MODEL_NAMES:
                Xf, Xp = cast_for_model(X_tr, model), cast_for_model(X_te, model)
                fit_times, pred_times = [], []
                clf = None
                for _ in range(n_repeat):
                    clf = make_model(model, seed=seed)
                    t0 = time.perf_counter(); clf.fit(Xf, view.y_tr[tr]); fit_times.append(time.perf_counter() - t0)
                    t0 = time.perf_counter(); clf.predict(Xp); pred_times.append(time.perf_counter() - t0)
                buf = io.BytesIO()
                joblib.dump(clf, buf)
                rows.append(
                    {
                        "view": v, "filter": filt, "model": model,
                        "n_cols_full": n_full, "n_cols_kept": n_kept,
                        "pct_reduction": round(100 * (1 - n_kept / n_full), 1),
                        "select_fit_s": round(select_s, 4),
                        "fit_s_mean": round(float(np.mean(fit_times)), 4),
                        "predict_s_per_1000": round(float(np.mean(pred_times)) / max(len(te), 1) * 1000, 4),
                        "model_size_kb": round(buf.getbuffer().nbytes / 1024, 1),
                    }
                )
        logger.info("cost done: %s", v)
    return pd.DataFrame(rows)


def seed_stability(views: list[str], e3_dir: Path) -> pd.DataFrame:
    rows = []
    for v in views:
        for filt in FILTER_NAMES:
            for model in sorted(SEEDED_MODELS):
                p = e3_dir / f"{v}_{filt}_{model}.csv"
                if not p.exists():
                    continue
                d = pd.read_csv(p)
                d = d[d["mcc"].notna()]
                if d.empty:
                    continue
                per_seed = d.groupby("seed")["mcc"].median()
                rows.append(
                    {
                        "view": v, "filter": filt, "model": model,
                        "n_seeds": int(d["seed"].nunique()),
                        "mcc_mean_over_seeds": round(float(per_seed.mean()), 4),
                        "mcc_std_over_seeds": round(float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0, 4),
                        "mcc_min": round(float(per_seed.min()), 4),
                        "mcc_max": round(float(per_seed.max()), 4),
                        "seed_spread": round(float(per_seed.max() - per_seed.min()), 4),
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=[v for v in VIEW_ORDER if v in DEFAULT_VIEWS])
    parser.add_argument("--locked", type=Path, default=Path("configs/locked.yaml"))
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--stages", nargs="+", default=["closed_set", "cost", "seed"])
    args = parser.parse_args(argv)

    locked = yaml.safe_load(open(args.locked))
    pd.set_option("display.width", 220)

    if "closed_set" in args.stages:
        cs = closed_set(args.views)
        print("\n=== P6.6a — closed-set random 80/20 (median MCC by view x model) ===")
        print(cs.groupby(["view", "model"])["mcc"].median().unstack("model").round(3).to_string())
        ResultsWriter.write_summary(cs, Path("results/p6/p66_closed_set.csv"))

    if "cost" in args.stages:
        cost = cost_table(args.views, locked)
        print("\n=== P6.6b — cost at the locked budget (columns kept and reduction) ===")
        print(cost.groupby(["view", "filter"])[["n_cols_kept", "pct_reduction"]].first().to_string())
        print("\n    fit time (s) by model, filter='none' vs locked filters:")
        print(cost.pivot_table(index=["view", "filter"], columns="model", values="fit_s_mean").round(3).to_string())
        ResultsWriter.write_summary(cost, Path("results/p6/p66_cost.csv"))

    if "seed" in args.stages:
        seeds = seed_stability(args.views, args.e3_dir)
        print("\n=== P6.6c — seed stability on M1 (rf, lightgbm) ===")
        print(seeds.groupby(["view", "model"])[["n_seeds", "mcc_std_over_seeds", "seed_spread"]]
              .agg({"n_seeds": "min", "mcc_std_over_seeds": "median", "seed_spread": "max"}).to_string())
        print(f"\n  median across-seed std: {seeds['mcc_std_over_seeds'].median():.4f}")
        print(f"  max across-seed spread: {seeds['seed_spread'].max():.4f}")
        ResultsWriter.write_summary(seeds, Path("results/p6/p66_seed_stability.csv"))


if __name__ == "__main__":
    main()
