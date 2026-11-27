"""T14 — LOFO (M1) sensitivity to selector/scaler order on the two scaled views (Phase 9; second-audit E-5).

Appendix C.2 stated that correcting the pipeline order changes MCC by "<= 0.003
on header and 0 on entropy". That figure came from re-running **MFS only** (T7).
The second audit re-ran the *M3* protocol under both orders and found a far
larger effect: 65 of 368 cells move by more than 0.02 MCC, 39 by more than 0.05,
one by 0.175, and header `var_topk` is *worse* by a median of 0.073 under the
corrected order.

This script supplies the missing LOFO-side measurement for the four selectors
the audit named (chi2, variance, DF, L1-LR), so Appendix C can report the order
effect on the protocol the filter comparison actually uses, rather than quoting
an M3 number or an MFS-only number for it.

Only header and entropy are affected: the sparse views have no scaler, so their
step order is a no-op (the audit measured 0/16 differences there).

Pure re-read of two frozen e3 grids -- the legacy-order logs written in Phase 3-6
(`results/e3/<view>_<filter>_<model>.csv`) and the selector-first logs written by
`pipeline_lofo_m1.py --tag-suffix _selfirst`. Fits nothing, touches no test data.

Output: results/p9/t14_order_effect_m1.csv   (one row per view x filter x model)
        results/p9/t14_order_effect_summary.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

logger = logging.getLogger(__name__)

VIEWS = ["header", "entropy"]
FILTERS = ["chi2_topk", "var_topk", "df_topk", "l1_lr", "mfs"]
MODELS = ["knn", "lightgbm", "linsvc", "logreg", "rf"]


def _median_mcc(path: Path) -> float | None:
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[d["mcc"].notna()]
    return float(d["mcc"].median()) if not d.empty else None


def collect(e3_dir: Path) -> pd.DataFrame:
    rows = []
    for view in VIEWS:
        for filt in FILTERS:
            for model in MODELS:
                legacy = _median_mcc(e3_dir / f"{view}_{filt}_{model}.csv")
                selfirst = _median_mcc(e3_dir / f"{view}_{filt}_selfirst_{model}.csv")
                if legacy is None or selfirst is None:
                    logger.warning("skipping %s/%s/%s (legacy=%s, selfirst=%s)",
                                   view, filt, model, legacy is not None, selfirst is not None)
                    continue
                rows.append({
                    "view": view, "filter": filt, "model": model,
                    "mcc_legacy": legacy, "mcc_selfirst": selfirst,
                    "delta": selfirst - legacy,
                })
    return pd.DataFrame(rows)


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (view, filt), g in d.groupby(["view", "filter"]):
        rows.append({
            "view": view, "filter": filt, "n_cells": len(g),
            "delta_median": g["delta"].median(),
            "delta_min": g["delta"].min(),
            "delta_max": g["delta"].max(),
            "delta_abs_max": g["delta"].abs().max(),
            "n_abs_gt_0.02": int((g["delta"].abs() > 0.02).sum()),
            "n_abs_gt_0.05": int((g["delta"].abs() > 0.05).sum()),
        })
    out = pd.DataFrame(rows)
    total = pd.DataFrame([{
        "view": "ALL", "filter": "ALL", "n_cells": len(d),
        "delta_median": d["delta"].median(),
        "delta_min": d["delta"].min(),
        "delta_max": d["delta"].max(),
        "delta_abs_max": d["delta"].abs().max(),
        "n_abs_gt_0.02": int((d["delta"].abs() > 0.02).sum()),
        "n_abs_gt_0.05": int((d["delta"].abs() > 0.05).sum()),
    }])
    return pd.concat([out, total], ignore_index=True)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p9"))
    args = p.parse_args(argv)

    d = collect(args.e3_dir)
    if d.empty:
        logger.error("no matched legacy/selfirst pairs found in %s", args.e3_dir)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = args.out_dir / "t14_order_effect_m1.csv"
    summ = args.out_dir / "t14_order_effect_summary.csv"
    d.sort_values("delta").to_csv(cells, index=False)
    s = summarize(d)
    s.to_csv(summ, index=False)
    logger.info("wrote %s (%d cells)", cells, len(d))
    logger.info("wrote %s", summ)

    print(s.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
