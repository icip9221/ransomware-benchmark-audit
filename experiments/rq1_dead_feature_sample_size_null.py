"""T25 — finite-sample null for "dead-on-test" columns and for the PCA contraction (Phase 17, review M1).

Why
---
Section 5.1 reports that 11.9 / 67.3 / 91.9 / 77.7 % of header / entropy / DLL / API
columns vary on the 2,157 training rows but are constant on the 518 test rows
(category B), and that k95 falls from 278 to 28 (DLL) and 492 to 68 (API). The
first-round peer review (Major Comment 1) points
out that a sparse column is likely to be constant in ANY sample of 518 rows, so
neither number says anything about family shift until it is compared with what
a 518-row sample of the training distribution itself would show.

Pre-registered design (fixed before the first run)
--------------------------------------------------
* Data: TRAINING rows only (``ViewData.X_tr``). The observed test-side values are
  read from the committed ``results/e1_taxonomy.csv`` and ``results/e7_effdim.csv``;
  this script never reads ``X_te`` and is therefore not a test access.
* A draw S is a subset of 518 training rows with the test composition: 385
  ransomware + 133 benign, without replacement. Two nulls:
    iid       ransomware rows drawn uniformly — pure sample-size/sparsity effect;
    family    training families taken in random order until they hold >= 385
              ransomware rows, then 385 rows drawn uniformly from those families —
              family holdout WITHIN the training collection batch (sample size +
              family novelty, no batch change).
  Benign rows: 133 drawn uniformly from the 1,134 training benign rows in both nulls.
* Statistic (same definition as ColumnTaxonomy): a column is "dead in S" if it
  varies on the full training matrix and is constant on S; reported as a count and
  as a percentage of all columns, exactly like e1_taxonomy.csv's class B.
  Because S is part of the training matrix, a column that varies only inside S is
  live, never dead, so the null cannot be inflated by S's own rows.
* 1,000 draws per null and view for the taxonomy (``default_rng(20261003)``,
  family-null stream ``20261003 + 1``); p = (1 + #{null >= observed}) / (1 + draws).
* Effective dimensionality: ``EffectiveDimensionality.summary`` (k95, participation
  ratio) on the first 200 draws of each null, compared with the train (2,157 rows)
  and test (518 rows) values in e7_effdim.csv.
* Prediction written down before running: the iid null will already make a large
  share of DLL/API columns dead (rare imports), so the observed DLL/API percentages
  will exceed it by less than they exceed zero; header will be near the null.
  Whichever way it comes out is the number to report.

Outputs (results/p17/, append-only via ResultsWriter)
  t25_dead_null_draws.csv     view, null, draw, n_rw_families, n_dead, n_live, pct_dead
  t25_dead_null_summary.csv   view, null, observed (e1), null mean / 2.5 / 97.5 %, p, excess
  t25_effdim_null.csv         view, null, draw, k95, participation_ratio, n_varying
  t25_effdim_null_summary.csv view, null, train/test (e7), null median / 2.5 / 97.5 %

Run
  .env/bin/python experiments/rq1_dead_feature_sample_size_null.py --draws 1000 --pca-draws 200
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
from scipy import sparse

from effdim.effdim import EffectiveDimensionality
from effdim.experiment import DEFAULT_VIEWS, ResultsWriter
from effdim.load import ViewLoader

logger = logging.getLogger(__name__)

SEED = 20261003
N_RW_TEST, N_BENIGN_TEST = 385, 133
OUT_DIR = Path("results/p17")


def col_varies(X) -> np.ndarray:
    """Boolean mask of non-constant columns (same rule as taxonomy._col_variance_nonzero)."""
    if sparse.issparse(X):
        X = X.tocsc()
        return np.asarray(X.min(axis=0).todense()).ravel() != np.asarray(X.max(axis=0).todense()).ravel()
    X = np.asarray(X)
    return X.min(axis=0) != X.max(axis=0)


def draw_iid(rw_idx, bn_idx, rng):
    return np.concatenate([rng.choice(rw_idx, N_RW_TEST, replace=False),
                           rng.choice(bn_idx, N_BENIGN_TEST, replace=False)]), np.nan


def draw_family(rw_idx, bn_idx, fam_rw, rng):
    fams = rng.permutation(np.unique(fam_rw))
    chosen, total = [], 0
    for f in fams:
        chosen.append(f)
        total += int((fam_rw == f).sum())
        if total >= N_RW_TEST:
            break
    pool = rw_idx[np.isin(fam_rw, chosen)]
    return np.concatenate([rng.choice(pool, N_RW_TEST, replace=False),
                           rng.choice(bn_idx, N_BENIGN_TEST, replace=False)]), len(chosen)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--pca-draws", type=int, default=200)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)

    obs_tax = pd.read_csv("results/e1_taxonomy.csv")
    obs_eff = pd.read_csv("results/e7_effdim.csv")
    loader, effdim = ViewLoader(), EffectiveDimensionality()

    draws, summ, eff_rows, eff_summ = [], [], [], []
    for view in args.views:
        v = loader.load(view)
        X = v.X_tr.tocsr() if sparse.issparse(v.X_tr) else np.asarray(v.X_tr)
        n_cols = X.shape[1]
        tr_varies = col_varies(X)
        rw_idx, bn_idx = np.where(v.y_tr == 1)[0], np.where(v.y_tr == 0)[0]
        fam_rw = v.fam_tr[rw_idx]
        assert len(rw_idx) == 1023 and len(bn_idx) == 1134, (len(rw_idx), len(bn_idx))
        obs_b = int(obs_tax[(obs_tax.view == view) & (obs_tax["class"] == "B")].n_cols.iloc[0])
        logger.info("%s: %d cols, %d vary on train, observed B=%d", view, n_cols, tr_varies.sum(), obs_b)

        for null, stream in (("iid", SEED), ("family", SEED + 1)):
            rng = np.random.default_rng(stream)
            nd = np.empty(args.draws, dtype=int)
            for d in range(args.draws):
                S, nfam = (draw_iid(rw_idx, bn_idx, rng) if null == "iid"
                           else draw_family(rw_idx, bn_idx, fam_rw, rng))
                s_varies = col_varies(X[S])
                nd[d] = int((tr_varies & ~s_varies).sum())
                draws.append({"view": view, "null": null, "draw": d, "n_rw_families": nfam,
                              "n_dead": nd[d], "n_live": int((tr_varies & s_varies).sum()),
                              "pct_dead": 100.0 * nd[d] / n_cols})
                if d < args.pca_draws:
                    e = effdim.summary(X[S])
                    eff_rows.append({"view": view, "null": null, "draw": d, "k95": e["k95"],
                                     "participation_ratio": e["participation_ratio"],
                                     "n_varying": e["n_varying"]})
            lo, hi = np.percentile(nd, [2.5, 97.5])
            summ.append({"view": view, "null": null, "n_cols": n_cols, "n_vary_train": int(tr_varies.sum()),
                         "observed_dead": obs_b, "observed_pct": 100.0 * obs_b / n_cols,
                         "null_mean": float(nd.mean()), "null_lo": float(lo), "null_hi": float(hi),
                         "null_mean_pct": 100.0 * nd.mean() / n_cols,
                         "null_lo_pct": 100.0 * lo / n_cols, "null_hi_pct": 100.0 * hi / n_cols,
                         "excess_pct": 100.0 * (obs_b - nd.mean()) / n_cols,
                         "p_null_ge_obs": (1 + int((nd >= obs_b).sum())) / (1 + len(nd)),
                         "n_draws": len(nd)})
            logger.info("  %-6s dead %.1f%% [%.1f, %.1f] vs observed %.1f%%", null,
                        summ[-1]["null_mean_pct"], summ[-1]["null_lo_pct"], summ[-1]["null_hi_pct"],
                        summ[-1]["observed_pct"])

            ed = pd.DataFrame([r for r in eff_rows if r["view"] == view and r["null"] == null])
            o = obs_eff[(obs_eff.view == view) & obs_eff.family.isna()].set_index("split")
            row = {"view": view, "null": null, "n_draws": len(ed),
                   "k95_train": int(o.loc["train", "k95"]), "k95_test": int(o.loc["test", "k95"]),
                   "pr_train": float(o.loc["train", "participation_ratio"]),
                   "pr_test": float(o.loc["test", "participation_ratio"])}
            for k in ("k95", "participation_ratio", "n_varying"):
                row[f"{k}_median"] = float(ed[k].median())
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.percentile(ed[k], [2.5, 97.5]))
            row["n_varying_test"] = int(o.loc["test", "n_varying"])
            eff_summ.append(row)
            logger.info("  %-6s k95 %.0f [%.0f, %.0f] vs train %d / test %d", null, row["k95_median"],
                        row["k95_lo"], row["k95_hi"], row["k95_train"], row["k95_test"])

    ResultsWriter.write_summary(pd.DataFrame(draws), args.out_dir / "t25_dead_null_draws.csv")
    ResultsWriter.write_summary(pd.DataFrame(summ), args.out_dir / "t25_dead_null_summary.csv")
    ResultsWriter.write_summary(pd.DataFrame(eff_rows), args.out_dir / "t25_effdim_null.csv")
    ResultsWriter.write_summary(pd.DataFrame(eff_summ), args.out_dir / "t25_effdim_null_summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(pd.DataFrame(summ).round(3).to_string(index=False))
        print(pd.DataFrame(eff_summ).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
