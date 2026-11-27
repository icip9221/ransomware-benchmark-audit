"""E10 — a fully crossed family x time design on BODMAS (Phase 17, review M5).

Why
---
E9's S0-S3 are not a crossed 2 x 2: S1 tests families first seen AFTER the training
window, S2 tests older families withheld from training, so "new family" means a
different population in the two cells, and no family identity appears in more than
one cell (peer review, Major Comment 5). The manuscript's sentence "neither novelty
alone nor the later window alone reproduces it; the coincidence of the two does"
therefore cannot be read as an interaction. This experiment crosses the two factors
with the SAME held-out family identities on both time sides, scored by the SAME
fitted model, and keeps E9's later-emerging families as a fifth, separate scenario.

Pre-registered design (fixed before the first run; nothing below was tuned on results)
------------------------------------------------------------------------------------
Data, windows, caps and helpers are IMPORTED from experiments/rq6_bodmas_family_time.py
(``load_all``, ``window``, ``cap_per_family``, ``fit_predict``, ``lofo_job``,
``mcc_at_prior``, ``conf``, TRAIN / TEST windows, CAP = 500 per family per side,
MIN_FAMILY = 20, BLOCK_VIEWS, TIME_DIMS). Feature sets: ``minus_time`` (2,372 columns,
E9's primary) and the four E9 single blocks (Header without time fields, Section,
Imports, ByteEntropy).

Families. "Big" = >= 20 samples in the corpus (as E9). F_both = big families with
>= 20 malware samples in the TRAIN window AND >= 20 in the TEST window (E9's S3 set).
Emerging = big families first seen on/after the end of the TRAIN window (E9's S1 set).

Repeats r = 0..4, ``default_rng(SEED + 100 + r)`` with E9's SEED: hold out H_r = 15
families of F_both, 5 from each size tertile (E9's S2 rule). Seen families
K_r = F_both minus H_r.

Training side (one model per repeat x feature set x model x seed):
  TRAIN-window malware of every big family except H_r (cap 500), minus a 20% hold-back
  of K_r's TRAIN-window rows (stratified by family) that forms cell S00;
  TRAIN-window benign A (80% of an 8,000-file draw, fixed across repeats).
Five test cells, all scored by that model:
  S00 seen families,     same window   — 20% hold-back of K_r, TRAIN window
  S01 seen families,     later window  — K_r malware in the TEST window (cap 500)
  S10 held-out families, same window   — H_r malware in the TRAIN window (cap 500)
  S11 held-out families, later window  — H_r malware in the TEST window (cap 500)
  EMG emerging families, later window  — E9's S1 test malware
  benign: same-window cells use benign B (the other 20%, 1,600 files); later-window cells
  use 1,600 TEST-window benign files (fixed draw), so every cell has the same benign n.
Models rf / lightgbm (2 seeds) and logreg (1), MaxAbs, default decision rule — E9's
blocks protocol. MCC is also reported at E9's common prior (0.0935, S1's test fraction, read from e9_manifest.json)
so cells with different malware counts are comparable.

Primary estimand: the interaction on prior-reweighted MCC and on AUROC,
    I = [m(S11) - m(S10)] - [m(S01) - m(S00)]
per repeat x feature set x model (seed median), summarised as the median over models
and the median / range over the five repeats. Negative I = held-out families lose MORE
in the later window than seen families do (the manuscript's "coincidence" reading).
Secondary: main effects (later window, held-out), EMG - S11 (emergence history at fixed
window and novelty), and a LOFO-minus-cell gap: LOFO k = 1 over the 10 largest training
families x 3 benign folds (seed 0) on the training side of each repeat.
Validity gate (as E9, before any detector fit): benign-only batch AUROC (RF + LR,
matched n = 634, 200 permutations, minus_time) must be <= 0.55 for benign A vs B (same
window) and is reported for benign A vs later-window benign.
Outcomes written before running:
  (a) I ~ 0 in every feature set (|median I| < 0.03 on reweighted MCC): novelty and time
      are additive on BODMAS; S1's single-block gaps reflect the emerging population
      (check EMG - S11) rather than an interaction;
  (b) I clearly negative in the blocks where E9 found an S1 gap: the interaction exists
      with identities held fixed, and the manuscript's reading survives;
  (c) I positive: the opposite of the manuscript's reading.

Outputs (results/p17/)
  e10_splits.csv, e10_families.csv, e10_batch.csv,
  e10_cells.csv        repeat, feature_set, model, seed, cell, mcc, mcc_reweighted, recall, fpr, auroc, family summary
  e10_effects.csv      repeat, feature_set, model, effects (seed medians)
  e10_lofo.csv, e10_gap.csv, e10_summary.csv

Run
  .env/bin/python experiments/rq6_bodmas_crossed.py --stage describe
  .env/bin/python experiments/rq6_bodmas_crossed.py --stage run --n-jobs 10
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, train_test_split

from effdim import audit
from effdim.models import SEEDED_MODELS
from experiments.rq6_bodmas_family_time import (BENIGN_CAP, BLOCK_VIEWS, CAP, SEED, TEST, TIME_DIMS, TRAIN, batch_job,
                                                    cap_per_family, conf, fit_predict, load_all, lofo_job, mcc_at_prior,
                                                    window)

logger = logging.getLogger(__name__)

OUT = Path("results/p17")
MIN_FAMILY = 20
N_HELD = 15
REPEATS = 5
N_SEEDS = 2
MODELS = ("rf", "lightgbm", "logreg")
LOFO_FAMILIES = 10
LOFO_BENIGN_FOLDS = 3
COMMON_PRIOR = json.loads(Path("results/p16/e9_manifest.json").read_text())["common_prior"]   # E9 S1 test fraction
VALIDITY_MAX = 0.55
CELLS = ("S00", "S01", "S10", "S11", "EMG")


def build(y, fam, ts, benign_ok):
    rng = np.random.default_rng(SEED + 100)
    mal = y == 1
    counts = pd.Series(fam[mal]).value_counts()
    big = set(counts[counts >= MIN_FAMILY].index)
    in_tr, in_te = window(ts, *TRAIN), window(ts, *TEST)
    c_tr = pd.Series(fam[mal & in_tr]).value_counts(); c_te = pd.Series(fam[mal & in_te]).value_counts()
    both = sorted(f for f in big if c_tr.get(f, 0) >= MIN_FAMILY and c_te.get(f, 0) >= MIN_FAMILY)
    first = pd.Series(ts[mal]).groupby(fam[mal]).min()
    emerging = sorted(f for f in big if first[f] >= np.datetime64(TRAIN[1]))

    ben_tr_all = np.flatnonzero((y == 0) & benign_ok & in_tr)
    ben_te_all = np.flatnonzero((y == 0) & benign_ok & in_te)
    ben_tr = np.sort(rng.choice(ben_tr_all, min(BENIGN_CAP, len(ben_tr_all)), replace=False))
    ben_a, ben_b = train_test_split(ben_tr, test_size=0.2, random_state=SEED + 100)
    ben_a, ben_b = np.sort(ben_a), np.sort(ben_b)
    ben_later = np.sort(rng.choice(ben_te_all, len(ben_b), replace=False))
    tr_mal_all = cap_per_family(np.flatnonzero(mal & in_tr & np.isin(fam, list(big))), fam, CAP, rng)
    emg = cap_per_family(np.flatnonzero(mal & in_te & np.isin(fam, emerging)), fam, CAP, rng)

    sizes = pd.Series(fam[tr_mal_all]).value_counts().reindex(both).sort_values(ascending=False)
    tert = np.array_split(sizes.index.to_numpy(), 3)
    reps, fam_rows = [], []
    for r in range(REPEATS):
        rr = np.random.default_rng(SEED + 100 + r)
        held = np.concatenate([rr.choice(t, N_HELD // 3, replace=False) for t in tert])
        seen = np.setdiff1d(both, held)
        k_rows = tr_mal_all[np.isin(fam[tr_mal_all], seen)]
        strat = fam[k_rows]
        k_fit, s00 = train_test_split(k_rows, test_size=0.2, random_state=SEED + 100 + r, stratify=strat)
        other = tr_mal_all[~np.isin(fam[tr_mal_all], np.r_[held, seen])]
        train = np.sort(np.r_[k_fit, other, ben_a])
        cells = {
            "S00": np.r_[np.sort(s00), ben_b],
            "S01": np.r_[cap_per_family(np.flatnonzero(mal & in_te & np.isin(fam, seen)), fam, CAP, rr), ben_later],
            "S10": np.r_[tr_mal_all[np.isin(fam[tr_mal_all], held)], ben_b],
            "S11": np.r_[cap_per_family(np.flatnonzero(mal & in_te & np.isin(fam, held)), fam, CAP, rr), ben_later],
            "EMG": np.r_[emg, ben_later],
        }
        assert not set(fam[train][y[train] == 1]) & set(held), "held-out family leaked into training"
        assert not set(fam[train][y[train] == 1]) & set(emerging), "emerging family in training"
        reps.append({"repeat": r, "train": train, "cells": cells, "held": held, "seen": seen})
        for f in held:
            fam_rows.append({"repeat": r, "role": "held", "family": f})
        for f in seen:
            fam_rows.append({"repeat": r, "role": "seen", "family": f})
    for f in emerging:
        fam_rows.append({"repeat": -1, "role": "emerging", "family": f})
    meta = {"n_big": len(big), "n_both": len(both), "n_emerging": len(emerging),
            "benign_a": len(ben_a), "benign_b": len(ben_b), "benign_later": len(ben_later)}
    return reps, pd.DataFrame(fam_rows), meta, (ben_a, ben_b, ben_later)


def describe(y, fam, reps, meta):
    rows = []
    for rp in reps:
        tr = rp["train"]
        row = {"repeat": rp["repeat"], "n_train_malware": int(y[tr].sum()), "n_train_benign": int((y[tr] == 0).sum()),
               "n_train_families": int(len(np.unique(fam[tr][y[tr] == 1])))}
        for c, idx in rp["cells"].items():
            row[f"{c}_malware"] = int(y[idx].sum()); row[f"{c}_benign"] = int((y[idx] == 0).sum())
            row[f"{c}_families"] = int(len(np.unique(fam[idx][y[idx] == 1])))
        rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False)); print(json.dumps(meta, indent=1))
    return df


def cell_job(X, y, fam, rep, fset, cols, model, seed, train, cells):
    union = np.unique(np.concatenate(list(cells.values())))
    s, pred, thr = fit_predict(model, seed, X[np.ix_(train, cols)], y[train], X[np.ix_(union, cols)])
    pos = {r: i for i, r in enumerate(union)}
    rows = []
    for c, idx in cells.items():
        j = np.fromiter((pos[r] for r in idx), int, len(idx))
        cf = conf(y[idx], pred[j])
        _, summ = audit.per_family_auroc(y[idx], s[j], fam[idx])
        rows.append({"repeat": rep, "feature_set": fset, "model": model, "seed": seed, "cell": c, **cf,
                     "mcc_reweighted": mcc_at_prior(cf["recall"], cf["fpr"], COMMON_PRIOR),
                     "auroc": float(roc_auc_score(y[idx], s[j])), "positive_fraction": float(y[idx].mean()),
                     **{k: v for k, v in summ.items() if k != "pooled_auroc"}})
    return rows


def lofo_rounds(y_tr, fam_tr):
    fams = pd.Series(fam_tr[y_tr == 1]).value_counts().index[:LOFO_FAMILIES]
    ben = np.flatnonzero(y_tr == 0)
    kf = KFold(LOFO_BENIGN_FOLDS, shuffle=True, random_state=SEED)
    for f in fams:
        for fold, (_, bte) in enumerate(kf.split(ben)):
            te = np.r_[np.flatnonzero((y_tr == 1) & (fam_tr == f)), ben[bte]]
            yield f, fold, np.setdiff1d(np.arange(len(y_tr)), te), te


def effects(cells: pd.DataFrame) -> pd.DataFrame:
    med = cells.groupby(["repeat", "feature_set", "model", "cell"])[["mcc_reweighted", "auroc", "mcc"]].median().reset_index()
    out = []
    for (r, fs, m), g in med.groupby(["repeat", "feature_set", "model"]):
        v = g.set_index("cell")
        for metric in ("mcc_reweighted", "auroc"):
            x = v[metric]
            out.append({"repeat": r, "feature_set": fs, "model": m, "metric": metric,
                        **{c: float(x[c]) for c in CELLS},
                        "later_window_seen": float(x["S01"] - x["S00"]),
                        "later_window_held": float(x["S11"] - x["S10"]),
                        "heldout_same_window": float(x["S10"] - x["S00"]),
                        "heldout_later_window": float(x["S11"] - x["S01"]),
                        "interaction": float((x["S11"] - x["S10"]) - (x["S01"] - x["S00"])),
                        "emerging_minus_S11": float(x["EMG"] - x["S11"])})
    return pd.DataFrame(out)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["describe", "run"], default="describe")
    p.add_argument("--npz", type=Path, default=Path("dataset/bodmas/bodmas.npz"))
    p.add_argument("--meta", type=Path, default=Path("dataset/bodmas/bodmas_metadata.csv"))
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=200)
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    X, y, fam, ts, benign_ok = load_all(a.npz, a.meta)
    reps, fam_tab, meta, (ben_a, ben_b, ben_later) = build(y, fam, ts, benign_ok)
    sdf = describe(y, fam, reps, meta)
    if a.stage == "describe":
        return 0
    sdf.to_csv(OUT / "e10_splits.csv", index=False)
    fam_tab.to_csv(OUT / "e10_families.csv", index=False)
    cols_minus = np.setdiff1d(np.arange(X.shape[1]), TIME_DIMS)
    fsets = {"minus_time": cols_minus, **{f"blk_{k}": v for k, v in BLOCK_VIEWS.items()}}

    # ---- validity gate: benign A vs B (same window) and A vs later window, before any detector fit
    bj = [delayed(batch_job)(X, y, name, 0, ben_a, te, cols_minus, a.n_perm)
          for name, te in (("A_vs_B_same_window", ben_b), ("A_vs_later_window", ben_later))]
    batch = pd.DataFrame([r for rows in Parallel(n_jobs=2)(bj) for r in rows])
    batch.to_csv(OUT / "e10_batch.csv", index=False)
    logger.info("batch:\n%s", batch[["split", "classifier", "observed_auroc", "p_perm", "full_sides_auroc"]].round(4).to_string(index=False))
    same = batch[batch.split == "A_vs_B_same_window"]
    if (same.observed_auroc > VALIDITY_MAX).any():
        msg = "VALIDITY CHECK FAILED: same-window benign batch AUROC > %.2f; no detector fitted.\n%s" % (VALIDITY_MAX, same.to_string())
        (OUT / "e10_VALIDITY_FAILED.txt").write_text(msg); logger.error(msg); return 1

    # ---- detectors: one fit per repeat x feature set x model x seed, scored on all five cells
    jobs = [delayed(cell_job)(X, y, fam, rp["repeat"], fs, cols, m, sd, rp["train"], rp["cells"])
            for rp in reps for fs, cols in fsets.items() for m in MODELS
            for sd in (range(N_SEEDS) if m in SEEDED_MODELS else [0])]
    logger.info("cell fits: %d", len(jobs))
    cells = pd.DataFrame([r for rows in Parallel(n_jobs=a.n_jobs)(jobs) for r in rows])
    cells.to_csv(OUT / "e10_cells.csv", index=False)
    eff = effects(cells)
    eff.to_csv(OUT / "e10_effects.csv", index=False)

    # ---- LOFO on each repeat's training side
    ljobs = []
    for rp in reps:
        tr = rp["train"]
        for held, fold, ia, ib in lofo_rounds(y[tr], fam[tr]):
            for fs, cols in fsets.items():
                for m in MODELS:
                    ljobs.append((rp["repeat"], fs, delayed(lofo_job)(X, y, fam, tr, cols, held, fold, ia, ib, m, 1, COMMON_PRIOR)))
    logger.info("LOFO fits: %d", len(ljobs))
    res = Parallel(n_jobs=a.n_jobs)(j for _, _, j in ljobs)
    lofo = pd.DataFrame([{"repeat": r, "feature_set": fs, **row} for (r, fs, _), row in zip(ljobs, res)])
    lofo.to_csv(OUT / "e10_lofo.csv", index=False)
    lm = lofo.groupby(["repeat", "feature_set", "model"])[["mcc", "mcc_reweighted", "auroc"]].median()
    cm = cells.groupby(["repeat", "feature_set", "model", "cell"])[["mcc", "mcc_reweighted", "auroc"]].median().reset_index()
    gap = cm.join(lm, on=["repeat", "feature_set", "model"], rsuffix="_lofo")
    for k in ("mcc", "mcc_reweighted", "auroc"):
        gap[f"gap_{k}"] = gap[f"{k}_lofo"] - gap[k]
    gap.to_csv(OUT / "e10_gap.csv", index=False)

    # ---- summary: median over models per repeat, then median / min / max over repeats
    rows = []
    per_rep = eff.groupby(["feature_set", "metric", "repeat"]).median(numeric_only=True).reset_index()
    for (fs, metric), g in per_rep.groupby(["feature_set", "metric"]):
        for q in ("S00", "S01", "S10", "S11", "EMG", "later_window_seen", "later_window_held",
                  "heldout_same_window", "heldout_later_window", "interaction", "emerging_minus_S11"):
            rows.append({"feature_set": fs, "metric": metric, "quantity": q, "median_over_repeats": float(g[q].median()),
                         "min": float(g[q].min()), "max": float(g[q].max())})
    gr = gap.groupby(["feature_set", "cell", "repeat"]).gap_mcc_reweighted.median().reset_index()
    for (fs, c), g in gr.groupby(["feature_set", "cell"]):
        rows.append({"feature_set": fs, "metric": "mcc_reweighted", "quantity": f"LOFO_gap_{c}",
                     "median_over_repeats": float(g.gap_mcc_reweighted.median()),
                     "min": float(g.gap_mcc_reweighted.min()), "max": float(g.gap_mcc_reweighted.max())})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "e10_summary.csv", index=False)
    (OUT / "e10_manifest.json").write_text(json.dumps({"seed": SEED + 100, "repeats": REPEATS, "n_held": N_HELD,
                                                         "models": MODELS, "n_seeds": N_SEEDS, "common_prior": COMMON_PRIOR,
                                                         "meta": meta, "wall_minutes": (time.perf_counter() - t0) / 60},
                                                        indent=2, default=str))
    pd.set_option("display.width", 220)
    print(summ[summ.quantity.isin(["interaction", "emerging_minus_S11", "LOFO_gap_S11", "LOFO_gap_S10", "LOFO_gap_EMG"])]
          .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
