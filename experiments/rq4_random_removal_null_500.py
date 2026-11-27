"""T31 — the T10 random-removal null extended from 50 to 500 draws per null (Phase 17, review M9).

Why
---
Section 5.5 reads the random-forest loss after removing the thirty designated
artifact columns (MCC 0.937 -> 0.686) against T10's matched random removals:
one-sided p = 0.22 (block-matched) and 0.31 (DF-matched), from fifty draws each. The
peer review (Major Comment 9) objects that fifty draws limit resolution and that
"not unusual" was written as "indistinguishable". This script extends the same null
to 500 draws per kind, so the tail probability and the null quantiles are estimated
ten times more finely. The wording fix is separate; this only sharpens the number.

Pre-registered design (fixed before the first run)
--------------------------------------------------
* Everything is IMPORTED from experiments/rq4_random_removal_null.py: ``random_drops``
  (same per-block counts as minus_BOTH, same eligibility rule, same DRAW_SEED, both
  nulls), ``evaluate`` (combined4 + L1 selection refit, rf and lightgbm x 10 seeds,
  identical to p65_combined4.run_m3), ``observed_medians`` (the frozen T2/P6.5 values)
  and ``summarize``.
* ``random_drops(view, 500, DRAW_SEED, kind)`` draws sequentially from one generator,
  so its first 50 sets are T10's 50 sets. Those are NOT re-evaluated: their stored
  results (results/p8/t10_ablation_null.csv) are reused, and draws 50-499 are new.
  As a reproduction check, draw 0 of each null IS re-evaluated and its per-model
  median MCC must equal T10's to 1e-9 (identical fits) — otherwise the run stops.
* p = (1 + #{draw median MCC <= observed}) / (1 + 500).
* Refits and scores the official test set 2 x 451 times -> post-hoc registry entry
  ``t31_ablation_null_ext``. A control only; nothing is selected from it.
* Prediction written down before running: p stays near 0.2-0.3 for the random forest.

Outputs (results/p17/)
  t31_ablation_null_ext.csv          per draw x model x seed (draws 0-499; 0-49 from T10)
  t31_ablation_null_ext_summary.csv  as T10's summary, 500 draws per null

Run
  .env/bin/python experiments/rq4_random_removal_null_500.py --n-draws 500 --n-jobs 8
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
from joblib import Parallel, delayed

from effdim.experiment import ResultsWriter
from effdim.load import COMBINED_VIEW, ViewLoader
from effdim.posthoc import load_locked, record
from experiments.rq4_random_removal_null import (DRAW_SEED, FILTER, MODELS, NULLS, evaluate, observed_medians,
                                           random_drops, summarize)
from experiments.rq4_combined_artifact_ablation import drop_columns

logger = logging.getLogger(__name__)
T10_DRAWS = Path("results/p8/t10_ablation_null.csv")
OUT_DIR = Path("results/p17")


def _eval_chunk(null_kind, items, locked, k, seeds):
    view = ViewLoader().load(COMBINED_VIEW)
    rows = []
    for i, cols in items:
        for r in evaluate(drop_columns(view, cols), locked, k, seeds):
            rows.append({"null": null_kind, "draw": i, "dropped": "|".join(cols), **r})
    return rows


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-draws", type=int, default=500)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)

    locked = load_locked()
    k = sum(locked[v]["k"] for v in ("header", "imported_dll", "function_call", "entropy"))
    view = ViewLoader().load(COMBINED_VIEW)
    old = pd.read_csv(T10_DRAWS)
    n_old = int(old.draw.max()) + 1

    frames = [old]
    t0 = time.perf_counter()
    for null_kind in NULLS:
        draws = random_drops(view, a.n_draws, DRAW_SEED, kind=null_kind)
        old_k = old[old.null == null_kind]
        # the first n_old sets must be T10's sets
        for i in range(n_old):
            stored = old_k[old_k.draw == i].dropped.iloc[0]
            if stored != "|".join(draws[i]):
                raise SystemExit(f"{null_kind} draw {i}: column set differs from T10 — RNG stream not reproduced")
        # reproduction check: re-evaluate draw 0
        chk = pd.DataFrame(_eval_chunk(null_kind, [(0, draws[0])], locked, k, a.seeds))
        for m in MODELS:
            mine = chk[chk.model == m].mcc.median()
            theirs = old_k[(old_k.draw == 0) & (old_k.model == m)].mcc.median()
            if abs(mine - theirs) > 1e-9:
                raise SystemExit(f"{null_kind}/{m} draw 0: {mine} != T10 {theirs}")
        logger.info("%s: T10 sets and draw-0 fit reproduced; evaluating draws %d-%d", null_kind, n_old, a.n_draws - 1)
        todo = [(i, draws[i]) for i in range(n_old, a.n_draws)]
        chunks = [todo[j:j + a.chunk] for j in range(0, len(todo), a.chunk)]
        res = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(_eval_chunk)(null_kind, c, locked, k, a.seeds) for c in chunks)
        frames.append(pd.DataFrame([r for rows in res for r in rows]))
        logger.info("%s done, %.1f min", null_kind, (time.perf_counter() - t0) / 60)

    draws_df = pd.concat(frames, ignore_index=True)
    summary = summarize(draws_df, observed_medians())
    out_d = ResultsWriter.write_summary(draws_df, a.out_dir / "t31_ablation_null_ext.csv")
    out_s = ResultsWriter.write_summary(summary, a.out_dir / "t31_ablation_null_ext_summary.csv")
    record(name="t31_ablation_null_ext",
           purpose="Peer review M9: T10's matched random-removal null extended from 50 to "
                   f"{a.n_draws} draws per null (draws 0-{n_old - 1} reused from T10, draw 0 re-fitted as a "
                   "reproduction check), combined4 + l1_lr + {rf, lightgbm} x 10 seeds.",
           config_used={"view": COMBINED_VIEW, "filter": FILTER, "models": list(MODELS), "nulls": list(NULLS),
                        "n_draws_per_null": a.n_draws, "draw_seed": DRAW_SEED, "seeds": a.seeds,
                        "locked_params": locked},
           outputs=[str(out_d), str(out_s)],
           notes="Control only; nothing selected from it. Observed values read from frozen T2/P6.5 files.")
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
