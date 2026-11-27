"""T26 — how much of the family-specific oracle-threshold gain is fitting flexibility? (Phase 17, review M6).

Why
---
Section 5.2 / Table 3 report that a separate test-optimised threshold per family
raises median family MCC by 0.132, against 0.030 for one test-optimised shared
threshold (T15). The peer review (Major Comment 6) notes that fifteen thresholds
fitted to the evaluation labels are bound to beat one, even if the families did
not differ at all, and asks for (a) a null in which family identity carries no
information and (b) an out-of-sample estimate. This script supplies both from the
frozen M3 predictions.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Input: ``results/m3_predictions.csv``, filter = none, the twenty view x model
cells, every stored seed. Pure re-read: nothing is fitted or re-scored (test-read
inventory: re-read class, no manifest entry).

Statistic (identical to T15): per (view, model, seed, family f), family f's
ransomware against the shared 133 test benign files,
    delta_f = MCC_f(best threshold for f) - MCC_f(deployed threshold);
the per-configuration median over seeds x families, then the median over the
twenty configurations. ``best threshold`` uses T15's candidate rule (all unique
scores, or 400 quantiles when there are more) so the observed value reproduces
results/p11/t15_summary.csv (asserted to 1e-6).

(a) Family-label permutation null. The fifteen family labels are permuted among
    the 385 test ransomware rows (family sizes preserved; the same permutation for
    every configuration and seed), and the statistic is recomputed. 1,000
    permutations, ``default_rng(20261003)``; p = (1 + #{null >= observed}) / 1,001.
    The null keeps every source of optimism (fifteen fitted thresholds, family
    sizes, class prior per family) and removes only family identity.
    Reported alongside: the same per-family statistic for ONE shared oracle
    threshold (fitted on pooled test labels, evaluated per family), so the two
    procedures are compared on the same per-family estimand.

(b) Split-half out-of-sample estimate. For each of 200 repeats
    (``default_rng(20261003 + 1)``), every family with >= 10 test ransomware rows
    (12 of 15) and the 133 benign rows are split at random into halves A / B.
    Thresholds are fitted on A only: one per family (family_A vs benign_A) and
    one shared (all families_A + benign_A). Both are evaluated on B (family_B vs
    benign_B) against the deployed threshold on B. Statistic per repeat: median
    over configurations of the median over seeds x families; reported as the
    median over repeats with 2.5 / 97.5 percentiles. The in-sample gain on A is
    reported too, so the optimism of fitting on the evaluation half is visible.

Prediction written down before running: the permutation null will reproduce a
large part of 0.132; the out-of-sample family gain will be well below 0.132.

Outputs (results/p17/)
  t26_threshold_null_draws.csv   perm, stat_family, stat_shared
  t26_threshold_splithalf.csv    repeat, own_in_A, own_oos_B, shared_oos_B
  t26_threshold_null_summary.csv quantity, value, lo, hi, p

Run
  .env/bin/python experiments/rq2_family_threshold_null.py --n-perm 1000 --n-split 200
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

from effdim.experiment import ResultsWriter
from experiments.rq2_threshold_vs_ranking import recover_threshold

logger = logging.getLogger(__name__)

SEED = 20261003
MIN_SPLIT = 10
OUT_DIR = Path("results/p17")


def candidates(s: np.ndarray) -> np.ndarray:
    """T15's candidate rule (best_threshold): all unique scores, or 400 quantiles."""
    c = np.unique(s)
    return np.quantile(s, np.linspace(0, 1, 400)) if len(c) > 400 else c


def mcc_at(pos: np.ndarray, neg: np.ndarray, t: np.ndarray) -> np.ndarray:
    """MCC of the rule score >= t for every t, from sorted positive / negative scores.

    Matches sklearn.matthews_corrcoef, including 0 when the denominator is 0.
    """
    t = np.atleast_1d(t)
    n1, n0 = len(pos), len(neg)
    tp = n1 - np.searchsorted(pos, t, side="left")
    fp = n0 - np.searchsorted(neg, t, side="left")
    fn, tn = n1 - tp, n0 - fp
    tp, fp, fn, tn = (a.astype(float) for a in (tp, fp, fn, tn))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)


def best_t(pos: np.ndarray, neg: np.ndarray) -> float:
    """First MCC-maximising candidate (T15 keeps the first strict improvement)."""
    c = candidates(np.r_[pos, neg])
    return float(c[int(np.argmax(mcc_at(pos, neg, c)))])


class Cell:
    """One (view, model, seed): sorted scores, deployed and pooled-oracle thresholds."""

    def __init__(self, g: pd.DataFrame, rw_ids: np.ndarray):
        g = g.set_index("id")
        self.t_dep = recover_threshold(g.reset_index())
        self.rw = g.loc[rw_ids, "score"].to_numpy(float)          # aligned to rw_ids
        self.bn = np.sort(g.loc[g.y_true == 0, "score"].to_numpy(float))
        self.t_pool = best_t(np.sort(self.rw), self.bn)


def stat(cells: dict, fam: np.ndarray, fams: np.ndarray) -> tuple[float, float]:
    """(median over configs of median over seeds x families) for own and shared-oracle gains."""
    own_cfg, sh_cfg = [], []
    for cfg, lst in cells.items():
        own, sh = [], []
        for c in lst:
            for f in fams:
                pos = np.sort(c.rw[fam == f])
                dep = mcc_at(pos, c.bn, c.t_dep)[0]
                own.append(mcc_at(pos, c.bn, best_t(pos, c.bn))[0] - dep)
                sh.append(mcc_at(pos, c.bn, c.t_pool)[0] - dep)
        own_cfg.append(np.median(own)); sh_cfg.append(np.median(sh))
    return float(np.median(own_cfg)), float(np.median(sh_cfg))


def split_half(cells: dict, fam: np.ndarray, fams: np.ndarray, n_bn: int, rng) -> dict:
    """One repeat of the split-half estimate (thresholds fitted on A, evaluated on B)."""
    keep = [f for f in fams if (fam == f).sum() >= MIN_SPLIT]
    half = {}
    for f in keep:
        idx = rng.permutation(np.where(fam == f)[0])
        half[f] = (idx[: len(idx) // 2], idx[len(idx) // 2:])
    bperm = rng.permutation(n_bn)
    bA, bB = bperm[: n_bn // 2], bperm[n_bn // 2:]
    res = {"own_in_A": [], "own_oos_B": [], "shared_oos_B": []}
    for cfg, lst in cells.items():
        acc = {k: [] for k in res}
        for c in lst:
            # benign scores are stored sorted; the split indexes that sorted array, which is
            # still a uniformly random half because bperm is a uniform permutation.
            nA, nB = np.sort(c.bn[bA]), np.sort(c.bn[bB])
            t_shared = best_t(np.sort(np.concatenate([c.rw[half[f][0]] for f in keep])), nA)
            for f in keep:
                pA, pB = np.sort(c.rw[half[f][0]]), np.sort(c.rw[half[f][1]])
                tA = best_t(pA, nA)
                acc["own_in_A"].append(mcc_at(pA, nA, tA)[0] - mcc_at(pA, nA, c.t_dep)[0])
                depB = mcc_at(pB, nB, c.t_dep)[0]
                acc["own_oos_B"].append(mcc_at(pB, nB, tA)[0] - depB)
                acc["shared_oos_B"].append(mcc_at(pB, nB, t_shared)[0] - depB)
        for k in res:
            res[k].append(np.median(acc[k]))
    return {k: float(np.median(v)) for k, v in res.items()} | {"n_families": len(keep)}


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-split", type=int, default=200)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)

    pred = pd.read_csv(args.predictions)
    pred = pred[pred["filter"] == "none"]
    ref = pred[(pred.view == "header") & (pred.model == "logreg")]
    rw = ref[ref.y_true == 1].sort_values("id")
    rw_ids, fam = rw["id"].to_numpy(), rw["family"].to_numpy()
    fams = np.unique(fam)
    assert len(rw_ids) == 385 and len(fams) == 15

    cells: dict = {}
    for (view, model, seed), g in pred.groupby(["view", "model", "seed"]):
        cells.setdefault((view, model), []).append(Cell(g, rw_ids))
    assert len(cells) == 20
    n_bn = len(next(iter(cells.values()))[0].bn)
    logger.info("%d configurations, %d (config, seed) cells", len(cells), sum(map(len, cells.values())))

    obs_own, obs_sh = stat(cells, fam, fams)
    t15 = pd.read_csv("results/p11/t15_summary.csv")
    t15_own = float(t15[t15.quantity.str.startswith("PER-FAMILY")].value.iloc[0])
    logger.info("observed own-threshold gain %.6f (T15 %.6f); shared-oracle per-family gain %.4f",
                obs_own, t15_own, obs_sh)
    if abs(obs_own - t15_own) > 1e-6:
        raise SystemExit(f"does not reproduce T15: {obs_own} vs {t15_own}")

    rng = np.random.default_rng(SEED)
    draws = []
    for k in range(args.n_perm):
        o, s = stat(cells, rng.permutation(fam), fams)
        draws.append({"perm": k, "stat_family": o, "stat_shared": s})
        if (k + 1) % 100 == 0:
            logger.info("  perm %d: null median so far %.4f", k + 1,
                        np.median([d["stat_family"] for d in draws]))
    nd = pd.DataFrame(draws)

    rng = np.random.default_rng(SEED + 1)
    sh = pd.DataFrame([{"repeat": r, **split_half(cells, fam, fams, n_bn, rng)} for r in range(args.n_split)])

    null = nd.stat_family.to_numpy()
    q = lambda x: (float(np.median(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    rows = [
        {"quantity": "observed: own-threshold gain (T15, 15 families)", "value": obs_own},
        {"quantity": "observed: shared pooled-oracle threshold, same per-family estimand", "value": obs_sh},
        dict(zip(("value", "lo", "hi"), q(null)), quantity="permutation null: own-threshold gain",
             p=(1 + int((null >= obs_own).sum())) / (1 + len(null))),
        {"quantity": "observed minus null median", "value": obs_own - float(np.median(null))},
        dict(zip(("value", "lo", "hi"), q(sh.own_in_A)), quantity=f"split-half: own gain in-sample on A (families n>={MIN_SPLIT})"),
        dict(zip(("value", "lo", "hi"), q(sh.own_oos_B)), quantity="split-half: own gain out-of-sample on B"),
        dict(zip(("value", "lo", "hi"), q(sh.shared_oos_B)), quantity="split-half: shared gain out-of-sample on B"),
    ]
    summary = pd.DataFrame(rows)
    ResultsWriter.write_summary(nd, args.out_dir / "t26_threshold_null_draws.csv")
    ResultsWriter.write_summary(sh, args.out_dir / "t26_threshold_splithalf.csv")
    ResultsWriter.write_summary(summary, args.out_dir / "t26_threshold_null_summary.csv")
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(summary.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
