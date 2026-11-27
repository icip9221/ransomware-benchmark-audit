"""E9 — the Section 6.1 protocol on a SECOND family-disjoint benchmark: BODMAS (Phase 16, R5).

Why
---
The manuscript's detector results rest on one benchmark (Moreira et al. 2024). On that
benchmark every held-out ransomware family also belongs to a later collection batch,
so "new family" and "new batch" cannot be separated. BODMAS (Yang et al. 2021) carries
a first-seen timestamp AND a family label for 57 293 malware samples, so the two can
be pulled apart with a 2 x 2 design. This is the only experiment in the repository
whose result can change the paper's message (Section 5.2); the three possible outcomes
are written down below BEFORE any number is seen.

Data (never touches the Moreira corpus; no post-hoc registry entry needed)
  dataset/bodmas/bodmas.npz (X: 134 435 x 2 381 EMBER v2 features, y) and
  bodmas_metadata.csv (timestamp = first-seen, family for malware). ``load``, ``TIME_DIMS``
  and ``BLOCKS`` are IMPORTED from experiments/rq6_bodmas_benign_batch.py (not copied). Feature set
  ``minus_time`` = 2 372 columns (drop dim 626 = PE compile timestamp and the 8 version
  fields 677-684; e8 showed these alone give 0.05-0.09 batch AUROC); ``full`` reported as a
  control on S1/S3 only.

Pilot looks already taken (declared, as e8 did): metadata-only counts on 2026-09-22 —
malware/benign per month, number of families with >= 20 samples, and for six candidate
cutoffs the number of families first seen after the cutoff. No feature matrix was opened and no model was fitted
before this docstring was frozen.

Design — fixed before running
-----------------------------
Windows (chosen from the METADATA-ONLY pilot table — no features, no fits; the roadmap
proposed train to 2020-03 / test from 2020-06, which leaves only 5 new families with >= 20
samples, one of them 670 samples; moving the cutoff two months earlier doubles the number of
new families). The gap is 2 months, NOT the ~1 year that separates Moreira's two builds;
BODMAS first-seen dates are a continuous feed, so "later batch" here means "a few months
later", a weaker batch contrast than Moreira's — stated as a caveat wherever S3 is read.
Confirmed by the author on 2026-09-22 before any fit.

  TRAIN window  2019-08-01 <= first-seen < 2020-01-01   (5 months)
  GAP           2020-01, 2020-02                          (excluded everywhere)
  TEST window   2020-03-01 <= first-seen < 2020-10-01   (7 months)

Families: only families with >= MIN_FAMILY = 20 samples in the whole corpus (132 of 582;
55 488 of 57 293 malware) for the main run; a sensitivity run with >= 10 (``--min-family 10
--holdout-only --tag _min10``) repeats the holdout measurements only. A family is NEW if its earliest first-seen is >= 2020-01-01 (no sample
before the end of the train window). Per-family cap: at most CAP = 500 samples per family
per side (subsample with ``default_rng(SEED)``) so one family cannot dominate pooled metrics.
Benign: at most 8 000 per side (``default_rng(SEED)``), always from the split's own window.

  Split                 test families                  test window     isolates
  S1 family_time        NEW families                   TEST window     new family + later batch (Moreira-like)
  S2 family_only (x5)   15 random TRAIN-window families TRAIN window    new family only
  S3 time_only          families present on BOTH sides TEST window     later batch only
  S0 closed             same families                  TRAIN window    reference (80/20 stratified by family)

  S1 train = all >= 20-sample families' malware in the TRAIN window + benign TRAIN window.
  S2 train = S1 train minus the 15 held-out families (repeats r = 0..4, ``default_rng(SEED + r)``,
             held-out families sampled with probability proportional to size rank strata:
             5 from the largest third, 5 middle, 5 smallest, so sizes are stratified);
             benign of the TRAIN window split 80/20 at random (same window on both sides).
  S3 train = TRAIN-window malware of families that ALSO have >= 20 samples in the TEST window
             (cap 500/side); test = their TEST-window malware; benign TRAIN vs TEST windows.
  S0       = TRAIN-window malware of >= 20 families and TRAIN-window benign, 80/20 random,
             stratified by family / class.

Models: ``effdim.models.make_model`` with the manuscript's fixed hyperparameters — rf,
lightgbm, logreg (3 seeds for rf / lightgbm; logreg deterministic); knn and linsvc added
only if the estimate stage allows. Scaler: MaxAbs fitted on the training side (EMBER dense
columns have extreme outliers; the Moreira min-max scaling would squash them).
Decision rule: probability 0.5 / margin 0 (default), exactly as the manuscript.

Primary comparison scale across S0-S3: pooled AUROC and per-family AUROC (threshold- and
prior-free). MCC at the default rule is reported alongside a PRIOR-REWEIGHTED MCC: the
confusion counts of every split (and of every LOFO round) are reweighted to one common
positive fraction, that of the S1 test side (Section 5.2 of the manuscript does the same
with the M3 fraction), so MCC differences between splits are not driven by class balance.

Order of execution and validity stop: the benign-only batch test runs FIRST for all split
instances (full n point estimate AND matched n = 634 per side with 200 permutations). If
S2 or S0 (same window on both sides) show matched-n AUROC > 0.55 the design is not
separating time from family: the script writes e9_VALIDITY_FAILED.txt, stops before any
detector fit, and the author is told before anything is interpreted.

Per-sample predictions of every holdout fit (score, prediction, family, row index) are
written to results/p16/e9_predictions/<split>_r<rep>_<feature_set>.csv so bootstrap
intervals and per-family tables can be recomputed without refitting.

Measurements per split instance x model (all via ``effdim.audit``):
  MCC / recall / FPR at the default rule, prior-reweighted MCC, pooled AUROC, per-family AUROC (median, macro,
  worst, fraction < 0.9 and < 0.5), threshold decomposition (deployed / oracle shared /
  oracle per family — oracles read labels, bounds only), and the benign-only batch AUROC
  between the split's benign train and benign test rows (RF + logreg, matched n = 634 per
  side as in e8, 200 permutations; plus a point estimate on the full benign sides).
  Validity check written down in advance: S1 and S3 batch AUROC should be clearly > 0.5;
  S2 and S0 (same window on both sides) should be ~0.5 with p > 0.05. If S2/S0 are NOT
  near 0.5 the design is broken and nothing else is interpreted.

LOFO on the S1 training side: leave-one-family-out over the 40 largest train families x
3 benign folds (KFold, seed SEED) x {rf, lightgbm, logreg} (seed 0) -> median MCC / AUROC;
LkFO with k in {5, 15} (20 iterations each) if time allows. Gap = LOFO median minus the
holdout median of each split (S1, S2, S3), paired per model; Moreira's number is +0.226.

Outcomes written before the numbers (mark the one that happens in the report):
  (A) gap(S1) large, gap(S2) small, gap(S3) large; batch AUROC S1, S3 >> 0.5 and S2 ~ 0.5
      -> the collection/time component explains most of the optimism; the Moreira
      finding generalises and this experiment separates what Moreira could not.
  (B) gap(S2) also large -> family novelty alone produces the optimism; the batch
      component is secondary; Section 5.2 must be softened.
  (C) all gaps small on BODMAS -> the effect is specific to the Moreira benchmark;
      still reportable, and the protocol is the instrument that distinguishes the cases.

Outputs (results/p16/, append-only)
  e9_splits.csv            one row per split instance: n and families per side, windows
  e9_split_families.csv    split, repeat, side, family, n  (every family named)
  e9_predictions/*.csv     per-sample holdout predictions (see above)
  e9_holdout_metrics.csv   split, repeat, feature_set, model, seed, mcc, recall, fpr, auroc, per-family summary
  e9_per_family.csv        split, repeat, model, family, n, auroc (seed 0)
  e9_threshold.csv         split, repeat, model, seed, deployed / oracle decomposition
  e9_batch.csv             split, repeat, classifier, observed_auroc (matched n), p_perm, full-side AUROC
  e9_lofo.csv, e9_lkfo.csv, e9_gap.csv
  e9_manifest.json         commit, timestamp, seed, sizes, wall time
  figures/fig16_bodmas_2x2.pdf, figures/fig16_bodmas_per_family.pdf

R7 (2026-09-23) --blocks: the same S0-S3 design per EMBER block used as a separate view, to
ask whether optimism appears once the representation is weaker than the 2,372-d full vector:
Header (626-687 minus the 9 time dims), Section (688-942), Imports (943-2222), ByteEntropy
(256-511). rf / lightgbm / logreg, 2 seeds, holdout + LOFO k=1 on the 25 largest train
families, same validity gate (per block), same common prior (S1 test fraction), per-sample
predictions under e9_predictions_blk_<block>/. Three outcomes written before running:
(a) a LOFO-holdout gap appears on S1/S3 but not S2 -> time drives optimism once capacity
drops; (b) AUROC leaves the ceiling but no gap -> BODMAS genuinely shows no optimism;
(c) AUROC stays >= 0.99 in every block -> the ceiling persists and blocks do not resolve it.
Outputs: results/p16/e9_blocks_{holdout_metrics,batch,gap,lofo,per_family,threshold}.csv
(concatenated over blocks with a `block` column) and figures/fig16_bodmas_blocks.pdf.

Run
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage describe   # split sizes only
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage estimate   # times one fit of each kind
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage run --n-jobs 10
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage run --n-jobs 10 --min-family 10 --holdout-only --tag _min10
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage estimate --blocks      # R7 timing
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage run --n-jobs 10 --blocks # R7 (~? h, see estimate)
  .env/bin/python experiments/rq6_bodmas_family_time.py --stage plot
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MaxAbsScaler

from effdim import audit
from effdim.models import SEEDED_MODELS, cast_for_model, make_model
from experiments.rq6_bodmas_benign_batch import BLOCKS as EMBER_BLOCKS, TIME_DIMS, load

logger = logging.getLogger(__name__)

SEED = 20260923
COMMON_PRIOR = None      # set at run time to the S1 test positive fraction
OUT = Path("results/p16")
TRAIN = ("2019-08-01", "2020-01-01")
TEST = ("2020-03-01", "2020-10-01")
MIN_FAMILY = 20          # overridden by --min-family (sensitivity run uses 10)
TAG = ""
CAP = 500
BENIGN_CAP = 8000
N_HELD_OUT_FAMILIES = 15
S2_REPEATS = 5
LOFO_MAX_FAMILIES = 40
LOFO_BENIGN_FOLDS = 3
LKFO_KS = (5, 15)
LKFO_ITER = 20
BATCH_MATCHED_N = 634
BATCH_PERM = 200
VALIDITY_MAX = 0.55      # same-window splits must stay at or below this matched-n batch AUROC
MODELS_CORE = ("rf", "lightgbm", "logreg")
MODELS_EXTRA = ("knn", "linsvc")
# R7: EMBER blocks used as separate views (Header without the 9 time dims)
BLOCK_VIEWS = {
    "Header": np.setdiff1d(np.arange(*EMBER_BLOCKS["Header"]), TIME_DIMS),
    "Section": np.arange(*EMBER_BLOCKS["Section"]),
    "Imports": np.arange(*EMBER_BLOCKS["Imports"]),
    "ByteEntropy": np.arange(*EMBER_BLOCKS["ByteEntropy"]),
}
N_SEEDS = 3


# ----------------------------------------------------------------------------- data
def load_all(npz: Path, meta: Path):
    X, ts, benign_ok = load(npz, meta)              # benign_ok = benign with usable timestamp
    m = pd.read_csv(meta)
    fam = m["family"].fillna("__benign__").astype(str).to_numpy()
    y = (m["family"].notna()).to_numpy().astype(int)
    d = np.load(npz)
    assert (d["y"].astype(int) == y).all(), "npz y must equal family.notna()"
    return X, y, fam, ts, benign_ok


def window(ts, lo, hi):
    return (ts >= np.datetime64(lo)) & (ts < np.datetime64(hi))


def cap_per_family(idx, fam, cap, rng):
    keep = []
    for f in np.unique(fam[idx]):
        ii = idx[fam[idx] == f]
        keep.append(ii if len(ii) <= cap else rng.choice(ii, cap, replace=False))
    return np.sort(np.concatenate(keep)) if keep else idx


def build_splits(y, fam, ts, benign_ok):
    """Return dict name -> list of (repeat, train_idx, test_idx, info)."""
    rng = np.random.default_rng(SEED)
    mal = y == 1
    counts = pd.Series(fam[mal]).value_counts()
    big = set(counts[counts >= MIN_FAMILY].index)
    in_tr, in_te = window(ts, *TRAIN), window(ts, *TEST)
    first = pd.Series(ts[mal]).groupby(fam[mal]).min()
    new_fams = {f for f in big if first[f] >= np.datetime64(TRAIN[1])}
    tr_mal = np.flatnonzero(mal & in_tr & np.isin(fam, list(big)))
    te_mal_new = np.flatnonzero(mal & in_te & np.isin(fam, list(new_fams)))
    ben_tr_all = np.flatnonzero((y == 0) & benign_ok & in_tr)
    ben_te_all = np.flatnonzero((y == 0) & benign_ok & in_te)
    ben_tr = np.sort(rng.choice(ben_tr_all, min(BENIGN_CAP, len(ben_tr_all)), replace=False))
    ben_te = np.sort(rng.choice(ben_te_all, min(BENIGN_CAP, len(ben_te_all)), replace=False))
    tr_mal_c = cap_per_family(tr_mal, fam, CAP, rng)
    te_new_c = cap_per_family(te_mal_new, fam, CAP, rng)
    splits: dict[str, list] = {}

    fam_rows = []

    def info(name, rep, tr_idx, te_idx, note):
        for side, idx in (("train", tr_idx), ("test", te_idx)):
            vc = pd.Series(fam[idx][y[idx] == 1]).value_counts()
            fam_rows.extend({"split": name, "repeat": rep, "side": side, "family": f, "n": int(n)} for f, n in vc.items())
        return {"split": name, "repeat": rep, "n_train_malware": int((y[tr_idx] == 1).sum()), "n_train_benign": int((y[tr_idx] == 0).sum()),
                "n_test_malware": int((y[te_idx] == 1).sum()), "n_test_benign": int((y[te_idx] == 0).sum()),
                "n_train_families": int(len(np.unique(fam[tr_idx][y[tr_idx] == 1]))), "n_test_families": int(len(np.unique(fam[te_idx][y[te_idx] == 1]))),
                "families_shared": int(len(set(fam[tr_idx][y[tr_idx] == 1]) & set(fam[te_idx][y[te_idx] == 1]))),
                "train_window": f"{TRAIN[0]}..{TRAIN[1]}", "test_window": note}

    # S1 family_time
    tr1 = np.r_[tr_mal_c, ben_tr]; te1 = np.r_[te_new_c, ben_te]
    splits["S1_family_time"] = [(0, tr1, te1, info("S1_family_time", 0, tr1, te1, f"{TEST[0]}..{TEST[1]} (new families)"))]
    # S2 family_only: hold out 15 train-window families, stratified by size tertile
    tr_fams = pd.Series(fam[tr_mal_c]).value_counts()
    tert = np.array_split(tr_fams.index.to_numpy(), 3)
    splits["S2_family_only"] = []
    for r in range(S2_REPEATS):
        rr = np.random.default_rng(SEED + 1 + r)
        held = np.concatenate([rr.choice(t, N_HELD_OUT_FAMILIES // 3, replace=False) for t in tert])
        ben_a, ben_b = train_test_split(ben_tr, test_size=0.2, random_state=SEED + 1 + r)
        te_m = tr_mal_c[np.isin(fam[tr_mal_c], held)]; tr_m = tr_mal_c[~np.isin(fam[tr_mal_c], held)]
        tr2, te2 = np.r_[tr_m, np.sort(ben_a)], np.r_[te_m, np.sort(ben_b)]
        splits["S2_family_only"].append((r, tr2, te2, info("S2_family_only", r, tr2, te2, f"{TRAIN[0]}..{TRAIN[1]} (held-out families)")))
    # S3 time_only: families with >= MIN_FAMILY samples in BOTH windows
    c_tr = pd.Series(fam[mal & in_tr]).value_counts(); c_te = pd.Series(fam[mal & in_te]).value_counts()
    shared = [f for f in big if c_tr.get(f, 0) >= MIN_FAMILY and c_te.get(f, 0) >= MIN_FAMILY]
    tr3m = cap_per_family(np.flatnonzero(mal & in_tr & np.isin(fam, shared)), fam, CAP, rng)
    te3m = cap_per_family(np.flatnonzero(mal & in_te & np.isin(fam, shared)), fam, CAP, rng)
    tr3, te3 = np.r_[tr3m, ben_tr], np.r_[te3m, ben_te]
    splits["S3_time_only"] = [(0, tr3, te3, info("S3_time_only", 0, tr3, te3, f"{TEST[0]}..{TEST[1]} (same families)"))]
    # S0 closed: 80/20 within the train window, stratified by family (malware) / class (benign)
    # stratify by family; families with < 5 in-window samples are pooled into one stratum
    fc = pd.Series(fam[tr_mal_c]).value_counts()
    strat = np.array([f if fc[f] >= 5 else "__small__" for f in fam[tr_mal_c]])
    m_a, m_b = train_test_split(tr_mal_c, test_size=0.2, random_state=SEED, stratify=strat)
    b_a, b_b = train_test_split(ben_tr, test_size=0.2, random_state=SEED)
    tr0, te0 = np.r_[np.sort(m_a), np.sort(b_a)], np.r_[np.sort(m_b), np.sort(b_b)]
    splits["S0_closed"] = [(0, tr0, te0, info("S0_closed", 0, tr0, te0, f"{TRAIN[0]}..{TRAIN[1]} (80/20)"))]
    meta_fam = pd.DataFrame(fam_rows)
    return splits, {"family_table": meta_fam, "n_big_families": len(big), "n_new_families": len(new_fams), "new_families": sorted(new_fams),
                    "n_shared_families_S3": len(shared), "benign_train_window": int(len(ben_tr_all)), "benign_test_window": int(len(ben_te_all))}


# ----------------------------------------------------------------------------- fitting
def fit_predict(model, seed, Xtr, ytr, Xte):
    sc = MaxAbsScaler().fit(Xtr)
    est = make_model(model, seed).fit(cast_for_model(sc.transform(Xtr), model), ytr)
    Xt = cast_for_model(sc.transform(Xte), model)
    if hasattr(est, "predict_proba"):
        s = est.predict_proba(Xt)[:, 1]; return s, (s >= 0.5).astype(int), 0.5
    s = est.decision_function(Xt); return s, (s >= 0).astype(int), 0.0


def mcc_at_prior(recall, fpr, pi):
    """MCC of a confusion matrix with the observed recall and FPR reweighted to positive fraction ``pi``
    (the Section 5.2 prior-sensitivity device); returns NaN when recall or FPR is undefined."""
    if not (np.isfinite(recall) and np.isfinite(fpr)):
        return np.nan
    tp, fn = pi * recall, pi * (1 - recall); fp, tn = (1 - pi) * fpr, (1 - pi) * (1 - fpr)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0


def conf(y, pred):
    y = y.astype(bool); pred = pred.astype(bool)
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum(); tn = (~pred & ~y).sum()
    return {"mcc": float(matthews_corrcoef(y.astype(int), pred.astype(int))), "recall": tp / (tp + fn) if tp + fn else np.nan,
            "fpr": fp / (fp + tn) if fp + tn else np.nan}


def holdout_job(X, y, fam, name, rep, tr, te, fset, cols, model, seed, prior):
    """``prior`` is passed explicitly: joblib workers re-import the module, so a module global would be None there."""
    t0 = time.perf_counter()
    s, pred, thr = fit_predict(model, seed, X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)])
    row = {"split": name, "repeat": rep, "feature_set": fset, "model": model, "seed": seed, "threshold": thr,
           **conf(y[te], pred), "auroc": float(roc_auc_score(y[te], s)), "positive_fraction": float(y[te].mean())}
    row["mcc_reweighted"] = mcc_at_prior(row["recall"], row["fpr"], prior)
    preds = pd.DataFrame({"model": model, "seed": seed, "row": te, "y_true": y[te], "family": fam[te], "score": s, "y_pred": pred})
    tab, summ = audit.per_family_auroc(y[te], s, fam[te])
    row.update({k: v for k, v in summ.items() if k != "pooled_auroc"})
    tsum, _ = audit.threshold_decomposition(y[te], s, fam[te], thr)
    row["fit_seconds"] = time.perf_counter() - t0
    return row, tab.assign(split=name, repeat=rep, feature_set=fset, model=model, seed=seed), \
        {"split": name, "repeat": rep, "feature_set": fset, "model": model, "seed": seed, **tsum}, preds


def batch_job(X, y, name, rep, tr, te, cols, n_perm):
    rng = np.random.default_rng(SEED)
    b_tr, b_te = tr[y[tr] == 0], te[y[te] == 0]
    rows = []
    # full sides, point estimate
    idx = np.r_[b_tr, b_te]; lab = np.r_[np.zeros(len(b_tr)), np.ones(len(b_te))].astype(int)
    full = audit.benign_batch_separability(X[np.ix_(idx, cols)], lab, n_perm=0, seed=0)
    # matched n (e8 convention) with permutation null
    a = rng.choice(b_tr, min(BATCH_MATCHED_N, len(b_tr)), replace=False); b = rng.choice(b_te, min(BATCH_MATCHED_N, len(b_te)), replace=False)
    idx = np.r_[a, b]; lab = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
    matched = audit.benign_batch_separability(X[np.ix_(idx, cols)], lab, n_perm=n_perm, seed=0, n_jobs=1)
    for _, r in matched.iterrows():
        rows.append({"split": name, "repeat": rep, "classifier": r.classifier, "n_per_side": int(len(a)), **{k: r[k] for k in r.index if k not in ("classifier",)},
                     "full_sides_auroc": float(full.set_index("classifier").loc[r.classifier, "observed_auroc"]),
                     "n_full_train": int(len(b_tr)), "n_full_test": int(len(b_te))})
    return rows


def lofo_job(X, y, fam, tr, cols, held, fold, tr_idx, te_idx, model, k, prior):
    s, pred, _ = fit_predict(model, 0, X[np.ix_(tr[tr_idx], cols)], y[tr[tr_idx]], X[np.ix_(tr[te_idx], cols)])
    c = conf(y[tr[te_idx]], pred)
    return {"k": k, "held": ";".join(map(str, np.atleast_1d(held))), "benign_fold": fold, "model": model, **c,
            "mcc_reweighted": mcc_at_prior(c["recall"], c["fpr"], prior), "auroc": float(roc_auc_score(y[tr[te_idx]], s))}


def lofo_rounds(y_tr, fam_tr, k, n_iter, rng):
    fams = pd.Series(fam_tr[y_tr == 1]).value_counts()
    ben = np.flatnonzero(y_tr == 0)
    kf = KFold(LOFO_BENIGN_FOLDS, shuffle=True, random_state=SEED)
    if k == 1:
        for f in fams.index[:LOFO_MAX_FAMILIES]:
            for fold, (_, bte) in enumerate(kf.split(ben)):
                te = np.r_[np.flatnonzero((y_tr == 1) & (fam_tr == f)), ben[bte]]
                yield f, fold, np.setdiff1d(np.arange(len(y_tr)), te), te
    else:
        for it in range(n_iter):
            held = rng.choice(fams.index.to_numpy(), k, replace=False)
            bte = rng.choice(ben, len(ben) // LOFO_BENIGN_FOLDS, replace=False)
            te = np.r_[np.flatnonzero((y_tr == 1) & np.isin(fam_tr, held)), bte]
            yield held, it, np.setdiff1d(np.arange(len(y_tr)), te), te


# ----------------------------------------------------------------------------- stages
def describe(splits, meta):
    df = pd.DataFrame([inf for lst in splits.values() for (_, _, _, inf) in lst])
    pd.set_option("display.width", 250); print(df.to_string(index=False)); print(json.dumps({k: v for k, v in meta.items() if k not in ("new_families", "family_table")}, indent=1))
    print("new families:", meta["new_families"])
    return df


def estimate(X, y, fam, splits, cols, models, n_jobs):
    _, tr, te, _ = splits["S1_family_time"][0]
    times = {}
    for m in models:
        t0 = time.perf_counter(); fit_predict(m, 0, X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)]); times[m] = time.perf_counter() - t0
        logger.info("  one %s fit on %d x %d: %.0fs", m, len(tr), len(cols), times[m])
    b_tr = tr[y[tr] == 0][:BATCH_MATCHED_N]; b_te = te[y[te] == 0][:BATCH_MATCHED_N]
    idx = np.r_[b_tr, b_te]; lab = np.r_[np.zeros(len(b_tr)), np.ones(len(b_te))].astype(int)
    t0 = time.perf_counter(); audit.benign_batch_separability(X[np.ix_(idx, cols)], lab, n_perm=0); tb = time.perf_counter() - t0
    logger.info("  one batch CV fit pair (rf + logreg, matched n): %.0fs", tb)
    n_inst = sum(len(v) for v in splits.values())
    n_hold = n_inst * sum(N_SEEDS if m in SEEDED_MODELS else 1 for m in models) + 2 * sum(N_SEEDS if m in SEEDED_MODELS else 1 for m in models)  # + 'full' on S1, S3
    t_hold = sum((N_SEEDS if m in SEEDED_MODELS else 1) * times[m] for m in models) * (n_inst + 2)
    t_batch = n_inst * (BATCH_PERM + 1) * tb
    n_lofo = LOFO_MAX_FAMILIES * LOFO_BENIGN_FOLDS + len(LKFO_KS) * LKFO_ITER
    t_lofo = n_lofo * sum(times[m] for m in models)
    total = (t_hold + t_batch + t_lofo) / n_jobs * 1.2
    logger.info("ESTIMATE: holdout %d fits ~%.0f min, batch %d instances x %d fits ~%.0f min, LOFO/LkFO %d rounds ~%.0f min "
                "-> %.1f h wall on %d jobs (+20%% overhead)", n_hold, t_hold / 60, n_inst, BATCH_PERM + 1, t_batch / 60, n_lofo, t_lofo / 60, total / 3600, n_jobs)
    return total / 3600


def run(X, y, fam, ts, splits, meta, models, n_jobs, lkfo, holdout_only=False, cols_override=None):
    global COMMON_PRIOR
    t_start = time.perf_counter()
    cols_minus = np.setdiff1d(np.arange(X.shape[1]), TIME_DIMS) if cols_override is None else np.asarray(cols_override); cols_full = np.arange(X.shape[1])
    _, tr1, te1, _ = splits["S1_family_time"][0]
    COMMON_PRIOR = float(y[te1].mean())
    logger.info("common prior for reweighted MCC = S1 test positive fraction = %.4f", COMMON_PRIOR)
    meta["family_table"].to_csv(OUT / f"e9_split_families{TAG}.csv", index=False)

    # ---- 1. benign-only batch test first (validity gate)
    if not holdout_only:
        bjobs = [delayed(batch_job)(X, y, name, rep, tr, te, cols_minus, BATCH_PERM) for name, lst in splits.items() for rep, tr, te, _ in lst]
        batch = pd.DataFrame([r for rows in Parallel(n_jobs=n_jobs)(bjobs) for r in rows]); batch.to_csv(OUT / f"e9_batch{TAG}.csv", index=False)
        logger.info("batch:\n%s", batch[["split", "repeat", "classifier", "observed_auroc", "p_perm", "full_sides_auroc"]].round(4).to_string(index=False))
        same_window = batch[batch.split.isin(["S2_family_only", "S0_closed"])]
        bad = same_window[same_window.observed_auroc > VALIDITY_MAX]
        if len(bad):
            msg = ("VALIDITY CHECK FAILED: same-window splits show matched-n batch AUROC > %.2f — time" % VALIDITY_MAX + " and family are not "
                   "separated by this design. No detector was fitted. Rows:\n" + bad.round(4).to_string(index=False))
            (OUT / f"e9_VALIDITY_FAILED{TAG}.txt").write_text(msg); logger.error(msg); return
        logger.info("validity check passed: same-window matched-n batch AUROC max = %.3f", same_window.observed_auroc.max())

    # ---- 2. holdout
    jobs = []
    for name, lst in splits.items():
        for rep, tr, te, _ in lst:
            fsets = [("minus_time", cols_minus)] + ([("full", cols_full)] if (name in ("S1_family_time", "S3_time_only") and cols_override is None) else [])
            for fset, cols in fsets:
                for m in models:
                    for sd in (range(N_SEEDS) if m in SEEDED_MODELS else [0]):
                        jobs.append(delayed(holdout_job)(X, y, fam, name, rep, tr, te, fset, cols, m, sd, COMMON_PRIOR))
    logger.info("holdout: %d fits", len(jobs))
    res = Parallel(n_jobs=n_jobs)(jobs)
    hold = pd.DataFrame([r[0] for r in res]); perfam = pd.concat([r[1] for r in res]); thr = pd.DataFrame([r[2] for r in res])
    hold.to_csv(OUT / f"e9_holdout_metrics{TAG}.csv", index=False); perfam.to_csv(OUT / f"e9_per_family{TAG}.csv", index=False); thr.to_csv(OUT / f"e9_threshold{TAG}.csv", index=False)
    pdir = OUT / f"e9_predictions{TAG}"; pdir.mkdir(exist_ok=True)
    for (name, rep, fset), grp in pd.DataFrame([r[0] for r in res]).groupby(["split", "repeat", "feature_set"]):
        frames = [r[3] for r in res if r[0]["split"] == name and r[0]["repeat"] == rep and r[0]["feature_set"] == fset]
        pd.concat(frames).to_csv(pdir / f"{name}_r{rep}_{fset}.csv", index=False)
    logger.info("holdout medians:\n%s", hold[hold.feature_set == "minus_time"].groupby(["split", "model"])[["mcc", "mcc_reweighted", "auroc", "family_median_auroc", "family_worst_auroc"]].median().round(3))
    if holdout_only:
        (OUT / f"e9_manifest{TAG}.json").write_text(json.dumps({"tag": TAG, "min_family": MIN_FAMILY, "holdout_only": True, "common_prior": COMMON_PRIOR,
                                                                  "wall_minutes": (time.perf_counter() - t_start) / 60, "n_holdout_fits": len(jobs)}, indent=2, default=str))
        return

    # ---- 3. LOFO / LkFO on the S1 training side
    rng = np.random.default_rng(SEED)
    rounds = list(lofo_rounds(y[tr1], fam[tr1], 1, 0, rng))
    ljobs = [delayed(lofo_job)(X, y, fam, tr1, cols_minus, held, fold, a, b, m, 1, COMMON_PRIOR) for held, fold, a, b in rounds for m in models]
    if lkfo:
        for k in LKFO_KS:
            ljobs += [delayed(lofo_job)(X, y, fam, tr1, cols_minus, held, it, a, b, m, k, COMMON_PRIOR) for held, it, a, b in lofo_rounds(y[tr1], fam[tr1], k, LKFO_ITER, rng) for m in models]
    logger.info("LOFO/LkFO: %d fits", len(ljobs))
    lofo = pd.DataFrame(Parallel(n_jobs=n_jobs)(ljobs)); lofo.to_csv(OUT / f"e9_lofo{TAG}.csv", index=False)
    metrics = ["mcc", "mcc_reweighted", "auroc"]
    lofo_med = lofo.groupby(["k", "model"])[metrics].median().reset_index()
    hold_med = hold[hold.feature_set == "minus_time"].groupby(["split", "model"])[metrics].median().reset_index()
    gaps = []
    for k, lm in lofo_med.groupby("k"):
        for split, hm in hold_med.groupby("split"):
            g = audit.lofo_vs_holdout_gap(lm.drop(columns="k"), hm.drop(columns="split"), keys=("model",), metrics=metrics); g["k"] = k; g["split"] = split; gaps.append(g)
    gap = pd.concat(gaps, ignore_index=True); gap.to_csv(OUT / f"e9_gap{TAG}.csv", index=False)
    logger.info("gap (LOFO k=1 minus holdout):\n%s", gap[(gap.k == 1) & (gap.model == "__median__")][["split", "gap_mcc", "gap_mcc_reweighted", "gap_auroc"]].round(3).to_string(index=False))
    manifest = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "train_window": TRAIN, "test_window": TEST,
                "min_family": MIN_FAMILY, "cap": CAP, "benign_cap": BENIGN_CAP, "models": list(models), "n_seeds": N_SEEDS, "common_prior": COMMON_PRIOR,
                "lofo_max_families": LOFO_MAX_FAMILIES, "lkfo": bool(lkfo), "batch_matched_n": BATCH_MATCHED_N, "batch_perm": BATCH_PERM,
                "meta": {k: v for k, v in meta.items() if k != "family_table"}, "wall_minutes": (time.perf_counter() - t_start) / 60,
                "n_holdout_fits": len(jobs), "n_lofo_fits": len(ljobs)}
    (OUT / f"e9_manifest{TAG}.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("done in %.1f min", manifest["wall_minutes"])


def combine_blocks():
    """Concatenate the per-block outputs into e9_blocks_*.csv with a `block` column."""
    for stem in ("holdout_metrics", "batch", "gap", "lofo", "per_family", "threshold", "splits"):
        frames = []
        for name in BLOCK_VIEWS:
            f = OUT / f"e9_{stem}_blk_{name}.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(block=name))
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(OUT / f"e9_blocks_{stem}.csv", index=False)
    logger.info("wrote results/p16/e9_blocks_*.csv")


def plot_blocks():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from effdim.plotting import MODEL_LABELS, Plotter
    hold = pd.read_csv(OUT / "e9_blocks_holdout_metrics.csv"); batch = pd.read_csv(OUT / "e9_blocks_batch.csv"); gap = pd.read_csv(OUT / "e9_blocks_gap.csv")
    order = ["S0_closed", "S2_family_only", "S3_time_only", "S1_family_time"]
    labels = {"S0_closed": "S0", "S2_family_only": "S2", "S3_time_only": "S3", "S1_family_time": "S1"}   # codes; caption spells them out
    blocks = list(BLOCK_VIEWS)
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 6.4), sharex=True)
    for j, blk in enumerate(blocks):
        h = hold[hold.block == blk].groupby(["split", "model"])[["auroc", "family_worst_auroc"]].median().reset_index()
        for m, g in h.groupby("model"):
            g = g.set_index("split").reindex(order)
            axes[0, j].plot(range(4), g["auroc"], marker="o", label=MODEL_LABELS.get(m, m))
            axes[1, j].plot(range(4), g["family_worst_auroc"], marker="o")
        gg = gap[(gap.block == blk) & (gap.k == 1) & (gap.model != "__median__")]
        for m, g in gg.groupby("model"):
            g = g.set_index("split").reindex(order); axes[2, j].plot(range(4), g["gap_mcc_reweighted"], marker="s")
        bm = batch[batch.block == blk].groupby("split").observed_auroc.median().reindex(order)
        axes[2, j].axhline(0, color="grey", ls=":", lw=.8)
        axes[0, j].set_title(f"{blk} ({len(BLOCK_VIEWS[blk])} cols)\nbatch AUROC S1: {bm['S1_family_time']:.2f}", fontsize=8)
        for r in range(3):
            axes[r, j].grid(alpha=.3); axes[r, j].tick_params(labelsize=7)
        axes[2, j].set_xticks(range(4)); axes[2, j].set_xticklabels([labels[o] for o in order], fontsize=8)
    axes[0, 0].set_ylabel("pooled AUROC", fontsize=8); axes[1, 0].set_ylabel("worst-family AUROC", fontsize=8)
    axes[2, 0].set_ylabel("LOFO $-$ holdout MCC\n(common prior)", fontsize=8); axes[0, 0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); Plotter().save(fig, Path("figures/fig16_bodmas_blocks.pdf"))


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from effdim.plotting import MODEL_LABELS, Plotter
    hold = pd.read_csv(OUT / "e9_holdout_metrics.csv"); hold = hold[hold.feature_set == "minus_time"]
    batch = pd.read_csv(OUT / "e9_batch.csv"); perfam = pd.read_csv(OUT / "e9_per_family.csv")
    order = ["S0_closed", "S2_family_only", "S3_time_only", "S1_family_time"]
    labels = {"S0_closed": "closed", "S2_family_only": "new families,\nsame window", "S3_time_only": "same families,\nlater window",
              "S1_family_time": "new families,\nlater window"}
    med = hold.groupby(["split", "model"])[["mcc", "auroc", "family_worst_auroc"]].median().reset_index()
    fig, axes2 = plt.subplots(2, 2, figsize=(7.2, 5.6)); axes = axes2.ravel()
    for ax, (col, title) in zip(axes[:3], (("mcc", "MCC (default rule)"), ("auroc", "pooled AUROC"), ("family_worst_auroc", "worst-family AUROC"))):
        for m, g in med.groupby("model"):
            g = g.set_index("split").reindex(order); ax.plot(range(4), g[col], marker="o", label=MODEL_LABELS.get(m, m))
        ax.set_title(title, fontsize=9); ax.grid(alpha=.3)
    bm = batch.groupby(["split", "classifier"])[["observed_auroc", "full_sides_auroc"]].median().reset_index()
    for c, g in bm.groupby("classifier"):
        g = g.set_index("split").reindex(order)
        line, = axes[3].plot(range(4), g["observed_auroc"], marker="s", label=f"{MODEL_LABELS.get(c, c)}, matched $n$")
        axes[3].plot(range(4), g["full_sides_auroc"], marker="s", ls="--", color=line.get_color(), alpha=.6, label=f"{MODEL_LABELS.get(c, c)}, full $n$")
    axes[3].axhline(0.5, color="grey", ls=":", lw=.8); axes[3].set_title("benign-only batch AUROC", fontsize=9); axes[3].grid(alpha=.3)
    for ax in axes:
        ax.set_xticks(range(4)); ax.set_xticklabels([labels[o] for o in order], fontsize=7); ax.tick_params(axis="y", labelsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left"); axes[3].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    Plotter().save(fig, Path("figures/fig16_bodmas_2x2.pdf"))
    # per-family AUROC: one point per family, models on separate rows, x zoomed to the upper range
    pf = perfam[(perfam.seed == 0) & (perfam.feature_set == "minus_time")]
    models = ["rf", "lightgbm", "logreg"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, sp in zip(axes, order):
        for i, m in enumerate(models):
            g = pf[(pf.split == sp) & (pf.model == m)]
            ax.scatter(g.auroc, i + rng.uniform(-0.18, 0.18, len(g)), s=7, alpha=.55)
        ax.set_title(labels[sp], fontsize=8); ax.set_xlabel("per-family AUROC", fontsize=8); ax.grid(alpha=.3, axis="x")
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels([MODEL_LABELS[m] for m in models], fontsize=7)
    lo = max(0.5, float(pf.auroc.min()) - 0.02); axes[0].set_xlim(lo, 1.002)
    fig.tight_layout()
    Plotter().save(fig, Path("figures/fig16_bodmas_per_family.pdf"))


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["describe", "estimate", "run", "plot"], default="describe")
    p.add_argument("--npz", type=Path, default=Path("dataset/bodmas/bodmas.npz")); p.add_argument("--meta", type=Path, default=Path("dataset/bodmas/bodmas_metadata.csv"))
    p.add_argument("--models", nargs="+", default=list(MODELS_CORE)); p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--no-lkfo", action="store_true")
    p.add_argument("--min-family", type=int, default=20, help="family size floor over the whole corpus (main 20; sensitivity 10)")
    p.add_argument("--holdout-only", action="store_true", help="sensitivity run: skip batch and LOFO")
    p.add_argument("--tag", default="", help="suffix for all outputs, e.g. _min10")
    p.add_argument("--blocks", action="store_true", help="R7: run the design per EMBER block (Header, Section, Imports, ByteEntropy)")
    a = p.parse_args(argv); OUT.mkdir(parents=True, exist_ok=True)
    global MIN_FAMILY, TAG
    MIN_FAMILY, TAG = a.min_family, a.tag
    if a.stage == "plot":
        if a.blocks:
            plot_blocks(); return
        plot(); return
    X, y, fam, ts, benign_ok = load_all(a.npz, a.meta)
    splits, meta = build_splits(y, fam, ts, benign_ok)
    df = describe(splits, meta)
    if a.stage == "describe":
        return
    cols_minus = np.setdiff1d(np.arange(X.shape[1]), TIME_DIMS)
    global N_SEEDS, LOFO_MAX_FAMILIES
    if a.blocks:
        N_SEEDS, LOFO_MAX_FAMILIES = 2, 25
        if a.stage == "estimate":
            # the Imports block is the largest; time it and scale by the summed block widths
            hrs = estimate(X, y, fam, splits, BLOCK_VIEWS["Imports"], a.models, a.n_jobs)
            widths = {k: len(v) for k, v in BLOCK_VIEWS.items()}
            scale = sum(0.35 + 0.65 * w / widths["Imports"] for w in widths.values())   # fixed overhead + width-proportional part
            logger.info("ESTIMATE (blocks): Imports-block run ~%.2f h; four blocks ~%.2f h (LkFO off, 2 seeds, LOFO 25 families)", hrs, hrs * scale)
            return
        for name, cols in BLOCK_VIEWS.items():
            TAG = f"_blk_{name}"
            logger.info("===== block %s: %d columns =====", name, len(cols))
            df.to_csv(OUT / f"e9_splits{TAG}.csv", index=False)
            run(X, y, fam, ts, splits, meta, a.models, a.n_jobs, False, a.holdout_only, cols_override=cols)
        combine_blocks(); return
    if a.stage == "estimate":
        estimate(X, y, fam, splits, cols_minus, a.models, a.n_jobs); return
    df.to_csv(OUT / f"e9_splits{TAG}.csv", index=False)
    run(X, y, fam, ts, splits, meta, a.models, a.n_jobs, not a.no_lkfo, a.holdout_only)


if __name__ == "__main__":
    main()
