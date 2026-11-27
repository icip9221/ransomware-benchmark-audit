"""P6 audit — can RQ3 be rescued, and is anything in the RQ3 pipeline actually broken?

Phase 6 concluded that RQ3 (min-family-support filtering improves detection of
unseen families) is refuted. Before accepting that, this script re-derives the
evidence and hunts for implementation faults that could have produced a false
negative. Five checks, all reproducible:

  1. MFS clause composition — how many kept columns come from the family-support
     clause (FS_tau >= m) versus the goodware escape clause (DF_GW >= delta).
     If delta dominates, the experiment never tested family support at all.
  2. MFS as a dead-column detector — of the true class-B (dead-on-test) columns,
     how many does MFS drop, and how much class-A does it sacrifice.
  3. Budget audit — confirm every filter actually received the locked column
     budget k, so the comparison is fair.
  4. The decisive oracle test on M3 — the true oracle keeps exactly the class-A
     columns; if removing exactly the dead columns does not help, no filter can.
  5. Scaler/selector ordering — MinMaxScaler runs before the selector for
     header/entropy, and MinMax maps each column's minimum to 0, so MFS's
     "presence" test (x != 0) sees artificial zeros on columns whose minimum is
     positive. Quantifies the damage.

Checks 1, 2 and 5 read train data plus the diagnostic taxonomy; check 4 reads
the already-saved M3 results. Nothing is refitted and no new test evaluation
happens, so this needs no post-hoc manifest entry.

Output: results/p6/p6_audit_rq3.csv (one row per check finding)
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
import yaml
from sklearn.preprocessing import MinMaxScaler

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.filters import MFSSelector
from effdim.load import ViewLoader
from effdim.models import MODEL_NAMES, SCALED_VIEWS, make_preprocessing_pipeline
from effdim.taxonomy import ColumnTaxonomy

logger = logging.getLogger(__name__)

VIEW_ORDER = ["header", "entropy", "imported_dll", "function_call"]
TOPK_FILTERS = ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs"]


def check1_clause_composition(views: list[str], locked: dict, legacy_order: bool = False) -> pd.DataFrame:
    rows = []
    for v in views:
        p = locked[v]
        view = ViewLoader().load(v)
        # Audit B9: compose the clauses on the pipeline as it actually runs
        # (make_preprocessing_pipeline), not on a bare MFSSelector over raw
        # values — under the Phase 3-6 scaler->selector order these differed
        # on header (62 vs 57 kept). ``pipeline_order`` records which order.
        prep = make_preprocessing_pipeline(
            v, "mfs", k=p["k"], seed=0,
            mfs_params={"m": p["m"], "tau": p["tau"], "delta": p["delta"]}, legacy_order=legacy_order,
        )
        prep.fit(view.X_tr, view.y_tr, selector__family=view.fam_tr)
        sel = prep.named_steps["selector"]
        fs_ok = sel.family_support_ >= p["m"]
        gw_ok = sel.df_gw_ >= p["delta"]
        kept = int(sel.mask_.sum())
        rows.append(
            {
                "check": "1_clause_composition", "view": v, "n_cols": int(view.X_tr.shape[1]),
                "pipeline_order": "scaler->selector" if legacy_order else "selector->scaler",
                "mfs_kept": kept,
                "only_family_support": int((fs_ok & ~gw_ok).sum()),
                "only_goodware_delta": int((~fs_ok & gw_ok).sum()),
                "both_clauses": int((fs_ok & gw_ok).sum()),
                "pct_kept_by_delta_alone": round(100 * (~fs_ok & gw_ok).sum() / max(kept, 1), 1),
            }
        )
    return pd.DataFrame(rows)


def check2_dead_column_detection(views: list[str], locked: dict) -> pd.DataFrame:
    rows = []
    tax = ColumnTaxonomy()
    for v in views:
        p = locked[v]
        view = ViewLoader().load(v)
        cls = tax.classify(view.X_tr, view.X_te)
        is_a, is_b = cls == "A", cls == "B"
        for label, delta in [("locked_delta", p["delta"]), ("delta_disabled", 1.01)]:
            sel = MFSSelector(m=p["m"], tau=p["tau"], delta=delta)
            sel.fit(view.X_tr, view.y_tr, family=view.fam_tr)
            keep = sel.mask_
            rows.append(
                {
                    "check": "2_dead_column_detection", "view": v, "variant": label,
                    "mfs_kept": int(keep.sum()),
                    "n_A": int(is_a.sum()), "n_B": int(is_b.sum()),
                    "pct_B_dropped": round(100 * (is_b & ~keep).sum() / max(is_b.sum(), 1), 1),
                    "pct_A_kept": round(100 * (is_a & keep).sum() / max(is_a.sum(), 1), 1),
                    "A_kept": int((is_a & keep).sum()), "B_kept": int((is_b & keep).sum()),
                }
            )
    return pd.DataFrame(rows)


def check3_budget(views: list[str], locked: dict, e3_dir: Path) -> pd.DataFrame:
    rows = []
    for v in views:
        for f in ["none"] + TOPK_FILTERS + ["oracle_a"]:
            path = e3_dir / f"{v}_{f}_rf.csv"
            if not path.exists():
                continue
            d = pd.read_csv(path)
            rows.append(
                {
                    "check": "3_budget", "view": v, "filter": f, "locked_k": locked[v]["k"],
                    "n_cols_median": int(d["n_cols_kept"].median()),
                    "n_cols_min": int(d["n_cols_kept"].min()),
                    "n_cols_max": int(d["n_cols_kept"].max()),
                }
            )
    return pd.DataFrame(rows)


def check4_oracle_on_m3(m3_path: Path) -> pd.DataFrame:
    m3 = pd.read_csv(m3_path)
    med = m3.groupby(["view", "filter", "model"])["mcc"].median()
    ncols = m3.groupby(["view", "filter"])["n_cols_kept"].first()
    rows = []
    for v in m3["view"].unique():
        for model in MODEL_NAMES:
            try:
                o, n = med[(v, "oracle_a", model)], med[(v, "none", model)]
            except KeyError:
                continue
            rows.append(
                {
                    "check": "4_true_oracle_on_M3", "view": v, "model": model,
                    "n_cols_oracle": int(ncols[(v, "oracle_a")]), "n_cols_none": int(ncols[(v, "none")]),
                    "m3_mcc_oracle": round(float(o), 4), "m3_mcc_none": round(float(n), 4),
                    "delta_oracle_minus_none": round(float(o - n), 4),
                }
            )
    return pd.DataFrame(rows)


def check5_scaler_before_selector(views: list[str], locked: dict) -> pd.DataFrame:
    rows = []
    for v in views:
        if v not in SCALED_VIEWS:
            continue
        p = locked[v]
        view = ViewLoader().load(v)
        X = np.asarray(view.X_tr)
        Xs = MinMaxScaler().fit_transform(X)
        raw = MFSSelector(m=p["m"], tau=p["tau"], delta=p["delta"])
        raw.fit(X, view.y_tr, family=view.fam_tr)
        scaled = MFSSelector(m=p["m"], tau=p["tau"], delta=p["delta"])
        scaled.fit(Xs, view.y_tr, family=view.fam_tr)
        rows.append(
            {
                "check": "5_scaler_before_selector", "view": v,
                "n_cols": int(X.shape[1]),
                "cols_with_positive_min": int((X.min(axis=0) > 0).sum()),
                "cells_turned_into_fake_zero": int(((Xs == 0) & (X != 0)).sum()),
                "mask_kept_raw": int(raw.mask_.sum()),
                "mask_kept_scaled": int(scaled.mask_.sum()),
                "mask_disagreement_cols": int((raw.mask_ != scaled.mask_).sum()),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=[v for v in VIEW_ORDER if v in DEFAULT_VIEWS])
    parser.add_argument("--locked", type=Path, default=Path("configs/locked.yaml"))
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--m3-results", type=Path, default=Path("results/m3_results.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/p6/p6_audit_rq3.csv"))
    args = parser.parse_args(argv)

    locked = yaml.safe_load(open(args.locked))
    pd.set_option("display.width", 200)

    parts = [
        ("1. MFS clause composition (does delta swallow family support?)",
         check1_clause_composition(args.views, locked)),
        ("2. MFS as a dead-column detector",
         check2_dead_column_detection(args.views, locked)),
        ("3. Budget audit (did every filter get the locked k?)",
         check3_budget(args.views, locked, args.e3_dir)),
        ("4. DECISIVE: the true oracle on M3 (keeps exactly class A)",
         check4_oracle_on_m3(args.m3_results)),
        ("5. Scaler-before-selector corruption of MFS presence counts",
         check5_scaler_before_selector(args.views, locked)),
    ]
    for title, df in parts:
        print(f"\n=== {title} ===")
        print(df.to_string(index=False))

    ResultsWriter.write_summary(pd.concat([df for _, df in parts], ignore_index=True), args.out)


if __name__ == "__main__":
    main()
