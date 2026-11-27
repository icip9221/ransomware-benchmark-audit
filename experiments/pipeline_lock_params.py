"""pipeline_lock_params.py — picks MFS's (m, tau, delta) per view from E3's m-sweep results on M1,
plus the resulting column budget k (for the top-k baselines), and writes configs/locked.yaml.

M3 (Phase 5, --i-am-sure-gated) may ONLY read this file — it must never
re-derive parameters from data itself (the study protocol Sec 4.6 rule 3).

Design decision: "median MCC" as the selection criterion is aggregated
across every model present in the sweep's result files (by default
logreg + knn — see pipeline_lofo_m1.py's m-sweep invocation), not
per-model. A single view-level m must be chosen for the whole grid, so
this pools across models rather than picking a specific one; flagged here
for confirmation.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yaml

from effdim.experiment import DEFAULT_VIEWS

logger = logging.getLogger(__name__)

_MFS_SWEEP_RE = re.compile(r"^mfs_m(\d+)$")


def _load_mfs_sweep(view: str, e3_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(e3_dir.glob(f"{view}_mfs_m*_*.csv")):
        # filename: <view>_mfs_m{M}_{model}.csv -- extract M from the 'filter' column instead
        # of the filename, since model names can contain underscores too.
        df = pd.read_csv(path)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No MFS sweep result files matching '{view}_mfs_m*_*.csv' in {e3_dir}")
    df = pd.concat(frames, ignore_index=True)
    if "error" in df.columns:
        # An all-empty-string "error" column round-trips through CSV as
        # blank cells, which pandas reads back as NaN (and infers the
        # whole column as float64, not string) rather than "" — normalize
        # before comparing, or every row looks like it "failed".
        df["error"] = df["error"].fillna("").astype(str)
    m_match = df["filter"].str.extract(_MFS_SWEEP_RE)
    if m_match[0].isna().any():
        bad = df.loc[m_match[0].isna(), "filter"].unique()
        raise ValueError(f"Non-sweep filter tags found where only mfs_m* expected: {bad}")
    df["m_value"] = m_match[0].astype(int)
    return df


def lock_view(view: str, e3_dir: Path, tau: float, delta: float) -> dict:
    df = _load_mfs_sweep(view, e3_dir)
    # A failed round has NaN mcc by construction; filtering on that is more
    # robust than the "error" column, which round-trips an all-blank CSV
    # column as NaN (not "") on read-back, so `error == ""` would drop
    # every row rather than just the failed ones.
    n_failed = int(df["mcc"].isna().sum())
    if n_failed:
        logger.warning("%s: dropping %d failed rows before locking", view, n_failed)
    df = df[df["mcc"].notna()]

    by_m = df.groupby("m_value")["mcc"].median().sort_index()
    best_m = int(by_m.idxmax())
    k = int(round(df.loc[df["m_value"] == best_m, "n_cols_kept"].median()))

    return {
        "m": best_m,
        "tau": tau,
        "delta": delta,
        "k": k,
        "median_mcc_at_best_m": round(float(by_m.max()), 4),
        "mcc_by_m": {int(m): round(float(v), 4) for m, v in by_m.items()},
        "n_rows_used": int(len(df)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--e3-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--tau", type=float, default=0.1, help="MFS tau — fixed, not swept in Phase 4")
    parser.add_argument("--delta", type=float, default=0.05, help="MFS delta — fixed per the study protocol")
    parser.add_argument("--out", type=Path, default=Path("configs/locked.yaml"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    locked: dict[str, dict] = {}
    for view in args.views:
        try:
            result = lock_view(view, args.e3_dir, args.tau, args.delta)
        except FileNotFoundError as exc:
            logger.warning("Skipping view '%s': %s", view, exc)
            continue
        locked[view] = result
        logger.info(
            "%s: locked m=%d tau=%s delta=%s -> k=%d (median MCC=%.3f, sweep=%s)",
            view, result["m"], args.tau, args.delta, result["k"],
            result["median_mcc_at_best_m"], result["mcc_by_m"],
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        yaml.safe_dump(locked, f, sort_keys=False)
    logger.info("Wrote locked params for %d view(s) to %s", len(locked), args.out)


if __name__ == "__main__":
    main()
