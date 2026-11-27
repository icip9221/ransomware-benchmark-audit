"""T30 — the selector-first pipeline as the primary analysis (Phase 17, review M7).

Why
---
The official-holdout results and Table 2 use the originally locked pipeline, which
min-max scales the header/entropy views BEFORE the selectors; MFS and the DF filters
test presence as ``x != 0``, and min-max maps every column minimum to 0, so 24 header
columns acquire fake zeros (effdim/models.py). The peer review (Major Comment 7) asks
for the semantically correct selector -> scaler -> model pipeline to become primary,
with the legacy pipeline as a sensitivity analysis. Earlier work covered pieces of
this: T14 compared the two orders under LOFO at the legacy budget, and the second
audit's s11 (deleted in commit 251b6fc) compared them on M3 at the legacy lock. None
used the corrected lock, configs/locked_selfirst.yaml (header m = 1, k = 71; entropy
unchanged at m = 1, k = 40). This script does.

What is order-sensitive
-----------------------
Only header and entropy: the import views have no scaler. Within those, ``none`` has
no selector and Oracle-A tests constancy, which min-max preserves, and MI-top-k is
invariant to the affine rescaling (sklearn standardises inside mutual_info_classif);
s11 measured exactly 0 for all three. Header changes budget (60 -> 71), so every
top-k header filter is rerun; entropy's budget is unchanged.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Stage ``m1`` (train only) reads LOFO logs from results/e3/:
  header        df/var/chi2/mi/l1_lr/mfs from the new run
                ``pipeline_lofo_m1.py --views header --filters df_topk var_topk chi2_topk
                mi_topk l1_lr mfs --k 71 --mfs-m 1 --tag-suffix _selfirst_lock``;
                none and oracle_a from the legacy logs (order- and budget-invariant);
  entropy       chi2/var/df/l1_lr/mfs from the existing ``_selfirst`` logs (T14; same
                lock), mi_topk / oracle_a / none legacy;
  DLL, API      legacy logs (no scaler, lock unchanged).
  It recomputes, with T3's exact statistics (``one_cell``, ``holm``) and T12's
  direction rule, the family-level significance counts of Table 2 and T19's TOST count
  (0.03 MCC, family unit), and prints them next to the legacy values.
Stage ``m3`` (refits on the official test set -> post-hoc registry ``t30_m3_selfirst``):
  ``m3_holdout._run_view`` for header and entropy with ``legacy_order=False`` and the
  corrected lock, ten seeds, val split as M3. Unfiltered rows must equal
  results/m3_results.csv exactly (asserted), since ``none`` has no selector.
  Output compared cell by cell with the legacy M3.
Prediction written down before running: Table 2's counts move by at most one or two
per selector; header MFS changes most; the unfiltered headline numbers cannot change.

Outputs (results/p17/ and results/m3_posthoc/)
  t30_m1_two_levels.csv       per (view, model, filter) statistics, corrected pipeline
  t30_table2.csv              family-level counts, corrected vs legacy (T12)
  t30_tost.csv                TOST per cell, corrected pipeline
  results/m3_posthoc/t30_m3_selfirst.csv, t30_m3_selfirst_predictions.csv
  t30_m3_compare.csv          legacy vs corrected M3 MCC per (view, filter, model)

Run
  .env/bin/python experiments/rq1_selector_first_primary.py --stage m3
  .env/bin/python experiments/rq1_selector_first_primary.py --stage m1   # after the e3 run above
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

from effdim.experiment import ResultsWriter
from effdim.posthoc import POSTHOC_DIR, record
from experiments.rq1_selector_stats_two_levels import FILTERS, MODELS, VIEWS, holm, one_cell
from experiments.stats_equivalence_mixedlm import DELTA_MCC, tost

logger = logging.getLogger(__name__)
OUT_DIR = Path("results/p17")

# which LOFO log tag to read for each (view, filter) under the corrected pipeline
SELFIRST_TAG = {
    ("header", f): f"{f}_selfirst_lock" for f in ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs"]
} | {
    ("entropy", f): f"{f}_selfirst" for f in ["df_topk", "var_topk", "chi2_topk", "l1_lr", "mfs"]
}


def corrected_lock() -> dict:
    legacy = yaml.safe_load(open("configs/locked.yaml"))
    sf = yaml.safe_load(open("configs/locked_selfirst.yaml"))
    out = {v: dict(p) for v, p in legacy.items()}
    for v in ("header", "entropy"):
        out[v].update({k: sf[v][k] for k in ("m", "tau", "delta", "k")})
    return out


def load(view, tag, model):
    d = pd.read_csv(f"results/e3/{view}_{tag}_{model}.csv")
    return d[d.mcc.notna()]


def stage_m1(out_dir: Path) -> None:
    rows, tost_rows = [], []
    for v in VIEWS:
        for m in MODELS:
            base = load(v, "none", m)
            nb = base.groupby(["held_family", "gw_fold"]).mcc.mean().groupby("held_family").mean()
            block = []
            for f in FILTERS:
                tag = SELFIRST_TAG.get((v, f), f)
                df_f = load(v, tag, m)
                cell = one_cell(v, m, f, df_f, base)
                r = {"view": v, "model": m, "filter": f, "log_tag": tag}
                for level, s in cell.items():
                    for k, val in s.items():
                        r[f"{level}_{k}"] = val
                block.append(r)
                nf = df_f.groupby(["held_family", "gw_fold"]).mcc.mean().groupby("held_family").mean()
                common = nb.index.intersection(nf.index)
                tost_rows.append({"view": v, "model": m, "filter": f, "log_tag": tag,
                                  **tost((nf[common] - nb[common]).to_numpy(), DELTA_MCC)})
            for level in ("fold", "family"):
                adj = holm([r[f"{level}_p_raw"] for r in block])
                for r, pa in zip(block, adj):
                    r[f"{level}_p_holm"] = float(pa)
                    r[f"{level}_sig"] = bool(pa < 0.05)
            rows += block
    t = pd.DataFrame(rows)
    ResultsWriter.write_summary(t, out_dir / "t30_m1_two_levels.csv")
    tt = pd.DataFrame(tost_rows)
    ResultsWriter.write_summary(tt, out_dir / "t30_tost.csv")

    legacy = pd.read_csv("results/p8/t12_significance_by_level.csv")
    legacy = legacy[(legacy.scope == "four_views") & (legacy.level == "family")].set_index("filter")
    out = []
    for f, g in t.groupby("filter"):
        paired = g.family_median_paired_diff
        direction = paired.where(paired != 0, g.family_mean_paired_diff)
        sig = g.family_sig
        out.append({"filter": f, "sig_better_selfirst": int((sig & (direction > 0)).sum()),
                    "sig_worse_selfirst": int((sig & (direction < 0)).sum()),
                    "sig_better_legacy": int(legacy.loc[f, "sig_better"]),
                    "sig_worse_legacy": int(legacy.loc[f, "sig_worse"]),
                    "tost_equivalent_selfirst": int(tt[tt["filter"] == f].equivalent.sum())})
    out = pd.DataFrame(out)
    legacy_tost = pd.read_csv("results/p15/t19_tost.csv") if Path("results/p15/t19_tost.csv").exists() else None
    ResultsWriter.write_summary(out, out_dir / "t30_table2.csv")
    print(out.to_string(index=False))
    print(f"TOST equivalent (corrected pipeline): {int(tt.equivalent.sum())} of {len(tt)}")
    if legacy_tost is not None:
        lt = legacy_tost[legacy_tost.result == "RQ3 filter vs none"]
        print(f"TOST equivalent (legacy, t19): {int(lt.equivalent.sum())} of {len(lt)}")


def stage_m3(out_dir: Path, seeds: int) -> None:
    import experiments.pipeline_holdout_m3 as M3
    from effdim.models import make_preprocessing_pipeline as orig

    M3.make_preprocessing_pipeline = lambda *a, **kw: orig(*a, **{**kw, "legacy_order": False})
    lock = corrected_lock()
    metric_rows, pred_rows = [], []
    for v in ("header", "entropy"):
        m, p = M3._run_view(v, lock, list(range(seeds)), 0.15, 0)
        metric_rows += m
        pred_rows += p
        logger.info("M3 selector-first %s: %d metric rows", v, len(m))
    res = pd.DataFrame(metric_rows)
    out_m = ResultsWriter.write_summary(res, POSTHOC_DIR / "t30_m3_selfirst.csv")
    out_p = ResultsWriter.write_summary(pd.DataFrame(pred_rows), POSTHOC_DIR / "t30_m3_selfirst_predictions.csv")
    record(name="t30_m3_selfirst",
           purpose="Peer review M7: official holdout re-evaluated for header and entropy with the selector-first "
                   "pipeline and the corrected lock (configs/locked_selfirst.yaml), to replace the legacy "
                   "scaler-first results as the primary analysis.",
           config_used={v: {k: lock[v][k] for k in ("m", "tau", "delta", "k")} for v in ("header", "entropy")}
                       | {"legacy_order": False, "seeds": seeds, "val_size": 0.15, "val_seed": 0},
           outputs=[str(out_m), str(out_p)],
           notes="Same _run_view as M3; only the step order and the header lock differ. Not used for model selection.")

    legacy = pd.read_csv("results/m3_results.csv")
    legacy = legacy[legacy.view.isin(["header", "entropy"])]
    K = ["view", "filter", "model", "seed"]
    mg = legacy.merge(res, on=K, suffixes=("_legacy", "_selfirst"))
    none = mg[mg["filter"] == "none"]
    if not np.allclose(none.mcc_legacy, none.mcc_selfirst) or not np.allclose(none.auroc_legacy, none.auroc_selfirst):
        raise SystemExit("unfiltered rows differ from m3_results.csv — the rerun is not the M3 protocol")
    cmp_ = (mg.groupby(["view", "filter", "model"])
              .agg(n_cols_legacy=("n_cols_kept_legacy", "first"), n_cols_selfirst=("n_cols_kept_selfirst", "first"),
                   mcc_legacy=("mcc_legacy", "median"), mcc_selfirst=("mcc_selfirst", "median"),
                   auroc_legacy=("auroc_legacy", "median"), auroc_selfirst=("auroc_selfirst", "median"))
              .reset_index())
    cmp_["d_mcc"] = cmp_.mcc_selfirst - cmp_.mcc_legacy
    ResultsWriter.write_summary(cmp_, out_dir / "t30_m3_compare.csv")
    with pd.option_context("display.width", 200):
        print(cmp_.round(4).to_string(index=False))
    print(f"cells with |d_mcc| > 0.02: {int((cmp_.d_mcc.abs() > 0.02).sum())} of {len(cmp_)}; "
          f"median d_mcc {cmp_.d_mcc.median():.4f}; max |d_mcc| {cmp_.d_mcc.abs().max():.4f}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["m1", "m3"], required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)
    stage_m1(a.out_dir) if a.stage == "m1" else stage_m3(a.out_dir, a.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
