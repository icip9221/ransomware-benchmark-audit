"""audit_split — run the manuscript's reporting protocol (Section 6.1) on YOUR split.

Give it a feature matrix, a malware label, a collection-batch label (which doubles
as the train/test split: batch 0 trains, batch 1 is held out) and, optionally, a
family label. It fits the manuscript's fixed-hyperparameter classifiers
(``effdim.models.make_model``; no tuning) and writes every measurement the protocol
asks for, plus a self-generated ``audit_report.md``.

Nothing here reads the Moreira benchmark. Every analysis that touches the held-out
rows is appended to ``<out-dir>/manifest.json`` (``effdim.audit.test_access_log``).

Inputs (all row-aligned; ``.npy``, ``.npz`` (key given as file.npz:key) or ``.csv``)
  --X        features, shape (n, d); a CSV header, if present, supplies column names
  --y        malware label {0, 1}
  --batch    collection batch {0, 1}; 0 = training batch, 1 = held-out batch
  --family   family label for malware rows (any placeholder for benign); optional
  --source   benign source of each row (e.g. distributor or installer type; any
             placeholder for malware); optional, enables the within-source batch test

Measurements written to --out-dir
  splits.csv            n per batch x class, families per side, shared families
  holdout_metrics.csv   per model x seed: MCC / recall / FPR at the default decision
                        rule (probability 0.5 or margin 0), pooled AUROC
  holdout_scores.csv    per model x seed x held-out row: score, prediction (so the
                        CIs of experiments/stats_bootstrap_intervals.py can be attached later)
  per_family.csv        per model: per-family AUROC table (T11 convention)
  per_family_summary.csv per model: pooled / median / macro / worst / frac < 0.9 / < 0.5
  threshold.csv         per model x seed: deployed vs oracle-shared vs oracle-per-family MCC
  batch.csv             benign-only batch AUROC (RF, logreg) with --n-perm permutations
  duplicates.csv        exact-duplicate feature vectors and all-zero rows, within and
                        across the split (nothing fitted)
  subgroups.csv         per model x seed: recall / FPR on held-out rows whose vector also
                        occurs in the training batch, on the others, and on all-zero rows,
                        with their malware and benign denominators
  sources.csv           with --source: benign rows per source and batch, and their share
  batch_by_source.csv   with --source: the benign-only batch test within each source with
                        at least --source-min-per-side rows per batch
  lofo.csv, gap.csv     with --lofo: leave-one-family-out on the training batch (up to
                        --lofo-max-families largest families x --lofo-benign-folds benign
                        folds), median MCC / AUROC, and the paired LOFO - holdout gap
  lkfo.csv, gap_k.csv   with --lofo-k [K]: hold out K training families at once
                        (--lofo-k-iter family draws x --lofo-k-benign-folds benign folds;
                        K defaults to the number of held-out-batch families), and the
                        paired gap to the holdout; training batch only
  ablation_null.csv     with --removed-cols: holdout MCC after removing those columns vs
                        --n-draws random removals matched on count (and block if
                        --blocks is given)
  manifest.json         append-only test-access registry
  audit_report.md       human-readable summary of all of the above

Which parts touch the held-out batch: holdout scoring, per-family, threshold and
subgroup tables score it; the batch tests fit on its benign rows; all of these are
recorded in manifest.json. LOFO and --lofo-k use the training batch only; the duplicate
table compares feature vectors and fits nothing.

Matching the manuscript's runs: they fit each model on a stratified 85% of its training
rows (--val-size 0.15), scale header and entropy features with min-max and leave the
binary DLL and API views unscaled (--scaler minmax / none). With those settings
--lofo-k 15 reproduces the leave-k-families-out folds of
experiments/rq2_leave_k_families_out.py row for row
(experiments/tool_audit_extensions_regression.py checks this on the training batch).

Examples (the Moreira regression runs are experiments/tool_audit_regression.py and
experiments/tool_audit_extensions_regression.py):
  env/bin/python experiments/audit_split.py --X X.npy --y y.npy --batch batch.npy \\
      --family family.npy --out-dir results/my_dataset --models rf lightgbm logreg \\
      --n-perm 200 --lofo --lofo-max-families 25 --lofo-k
  env/bin/python experiments/audit_split.py ... --source benign_source.csv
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
from scipy import sparse
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler

from effdim import audit
from effdim.models import MODEL_NAMES, SEEDED_MODELS, cast_for_model, make_model

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- IO
def load_array(spec: str, allow_names: bool = False):
    """Load ``file.npy`` / ``file.npz:key`` / ``file.csv``; returns (array, column_names|None)."""
    path, _, key = spec.partition(":")
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=True), None
    if p.suffix == ".npz":
        d = np.load(p, allow_pickle=True)
        return d[key or list(d.keys())[0]], None
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        names = list(df.columns) if allow_names and df.shape[1] > 1 else None
        arr = df.to_numpy()
        return (arr if arr.ndim > 1 and arr.shape[1] > 1 else arr.ravel()), names
    raise ValueError(f"unsupported input {spec}")


def scores_and_preds(est, X):
    """Default decision rule: probability 0.5 when available, else margin 0."""
    if hasattr(est, "predict_proba"):
        s = est.predict_proba(X)[:, 1]; return s, (s >= 0.5).astype(int), 0.5
    s = est.decision_function(X); return s, (s >= 0).astype(int), 0.0


def fit_rows(idx: np.ndarray, y: np.ndarray, val_size: float) -> np.ndarray:
    """Rows a model is fitted on: all of ``idx``, or with ``val_size`` > 0 a stratified
    share left out (seed 0), as the manuscript's runs leave out an internal validation split."""
    if val_size <= 0:
        return idx
    fit, _ = train_test_split(idx, test_size=val_size, random_state=0, stratify=y[idx])
    return fit


def fit_score(model, seed, scaler, X_tr, y_tr, X_te):
    if scaler == "none":
        Xtr, Xte = X_tr, X_te
    else:
        sc = MaxAbsScaler() if scaler == "maxabs" else MinMaxScaler()
        Xtr = sc.fit_transform(X_tr); Xte = sc.transform(X_te)
    est = make_model(model, seed)
    est.fit(cast_for_model(Xtr, model), y_tr)
    return scores_and_preds(est, cast_for_model(Xte, model))


def lkfo_fold(X, y, k, it, g, held, tr_idx, te_idx, models_and_seeds, scaler, val_size):
    """One leave-k-families-out round on the training batch: fit, score the held-out rows."""
    fit = fit_rows(tr_idx, y, val_size)
    rows = []
    for model, seed in models_and_seeds:
        s, pred, _ = fit_score(model, seed, scaler, X[fit], y[fit], X[te_idx])
        rows.append({"k": k, "iter": it, "benign_fold": g, "held_families": "|".join(map(str, held)), "model": model,
                     "seed": seed, "n_test": int(len(te_idx)), **confusion(y[te_idx], pred),
                     "auroc": float(roc_auc_score(y[te_idx], s))})
    return rows


def confusion(y, pred):
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum(); tn = (~pred & ~y).sum()
    return {"mcc": float(matthews_corrcoef(y.astype(int), pred.astype(int))),
            "recall": tp / (tp + fn) if tp + fn else float("nan"), "fpr": fp / (fp + tn) if fp + tn else float("nan")}


def md_table(df: pd.DataFrame, index: bool = False, floatfmt: str = "{:.3f}") -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    rule = "|" + "|".join("---" for _ in d.columns) + "|"
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.astype(str).to_numpy())
    return "\n".join([head, rule, body])


# ----------------------------------------------------------------------------- main
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--X", required=True); p.add_argument("--y", required=True); p.add_argument("--batch", required=True)
    p.add_argument("--family", default=None)
    p.add_argument("--source", default=None, help="optional benign source per row (enables the within-source batch test)")
    p.add_argument("--source-min-per-side", type=int, default=10)
    p.add_argument("--columns", default=None, help="optional text file, one column name per line")
    p.add_argument("--blocks", default=None, help="optional CSV with columns name,block (for matched random removal)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["rf", "lightgbm", "logreg"], choices=list(MODEL_NAMES))
    p.add_argument("--seeds", type=int, default=3, help="seeds for rf / lightgbm (others are deterministic)")
    p.add_argument("--scaler", choices=["maxabs", "minmax", "none"], default="maxabs")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="share of every training set left out of fitting (the manuscript's runs: 0.15)")
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--batch-max-per-side", type=int, default=8000, help="subsample benign rows per batch for the batch test")
    p.add_argument("--lofo", action="store_true"); p.add_argument("--lofo-max-families", type=int, default=40)
    p.add_argument("--lofo-benign-folds", type=int, default=3)
    p.add_argument("--lofo-k", nargs="?", const="match", default=None,
                   help="hold out K training families at once; without a value K = number of held-out-batch families")
    p.add_argument("--lofo-k-iter", type=int, default=20); p.add_argument("--lofo-k-benign-folds", type=int, default=5)
    p.add_argument("--removed-cols", default=None, help="comma list or text file of column names to ablate")
    p.add_argument("--n-draws", type=int, default=20); p.add_argument("--ablation-model", default="rf")
    p.add_argument("--n-jobs", type=int, default=1); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset-name", default="dataset")
    a = p.parse_args(argv)
    t_start = time.perf_counter()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    X, names = load_array(a.X, allow_names=True)
    y, _ = load_array(a.y); y = np.asarray(y).astype(int).ravel()
    batch, _ = load_array(a.batch); batch = np.asarray(batch).astype(int).ravel()
    fam = np.asarray(load_array(a.family)[0]).ravel() if a.family else None
    src = np.asarray(load_array(a.source)[0]).ravel().astype(str) if a.source else None
    if a.columns:
        names = [l.strip() for l in Path(a.columns).read_text().splitlines() if l.strip()]
    if names is None:
        names = [f"col_{j}" for j in range(X.shape[1])]
    assert len(y) == len(batch) == X.shape[0], "row counts differ"
    assert src is None or len(src) == len(y), "source has a different row count"
    tr, te = batch == 0, batch == 1
    record = audit.test_access_log(a.out_dir / "manifest.json")

    # ---- split description
    split_rows = [{"side": s, "n_benign": int(((y == 0) & m).sum()), "n_malware": int(((y == 1) & m).sum()),
                   "n_families": int(len(np.unique(fam[(y == 1) & m]))) if fam is not None else np.nan}
                  for s, m in (("train_batch0", tr), ("test_batch1", te))]
    shared = (len(np.intersect1d(fam[(y == 1) & tr], fam[(y == 1) & te])) if fam is not None else np.nan)
    splits = pd.DataFrame(split_rows); splits["families_shared_between_sides"] = shared
    splits.to_csv(a.out_dir / "splits.csv", index=False)
    logger.info("split: %s; shared families: %s", split_rows, shared)

    # ---- duplicate vectors and all-zero rows (descriptive, nothing fitted)
    dup, seen = audit.duplicate_vectors(X, batch, y, fam)
    pd.DataFrame([dup]).to_csv(a.out_dir / "duplicates.csv", index=False)
    zero = audit.zero_rows(X)
    groups = {"all": np.ones(int(te.sum()), bool), "seen_in_training_batch": seen[te], "not_seen": ~seen[te],
              "all_zero": zero[te]}
    logger.info("duplicates: %s held-out rows with a vector seen in training, %s all-zero rows",
                dup["test_rows_seen_in_train"], dup["all_zero_rows"])

    # ---- holdout metrics, per-family, threshold decomposition
    fit_tr = fit_rows(np.flatnonzero(tr), y, a.val_size)
    Xtr, Xte = X[fit_tr], X[te]
    hold_rows, score_rows, fam_tabs, fam_sums, thr_rows, sub_rows = [], [], [], [], [], []
    for model in a.models:
        seeds = range(a.seeds) if model in SEEDED_MODELS else [0]
        for seed in seeds:
            s, pred, thr = fit_score(model, seed, a.scaler, Xtr, y[fit_tr], Xte)
            sub_rows.append(audit.subgroup_rates(y[te], pred, groups).assign(model=model, seed=seed))
            row = {"model": model, "seed": seed, "threshold": thr, **confusion(y[te], pred),
                   "auroc": float(roc_auc_score(y[te], s))}
            if fam is not None:
                tab, summ = audit.per_family_auroc(y[te], s, fam[te])
                row.update({f"family_{k}" if not k.startswith("family") else k: v for k, v in summ.items() if k != "pooled_auroc"})
                if seed == 0:
                    fam_tabs.append(tab.assign(model=model)); fam_sums.append({"model": model, **summ})
                tsum, _ = audit.threshold_decomposition(y[te], s, fam[te], thr)
                thr_rows.append({"model": model, "seed": seed, **tsum})
            hold_rows.append(row)
            score_rows.append(pd.DataFrame({"model": model, "seed": seed, "row": np.flatnonzero(te), "y_true": y[te],
                                            "family": fam[te] if fam is not None else -1, "score": s, "y_pred": pred}))
            logger.info("holdout %-8s seed %d: MCC %.3f recall %.3f FPR %.3f AUROC %.3f", model, seed,
                        row["mcc"], row["recall"], row["fpr"], row["auroc"])
    holdout = pd.DataFrame(hold_rows); holdout.to_csv(a.out_dir / "holdout_metrics.csv", index=False)
    pd.concat(score_rows).to_csv(a.out_dir / "holdout_scores.csv", index=False)
    subgroups = pd.concat(sub_rows, ignore_index=True); subgroups.to_csv(a.out_dir / "subgroups.csv", index=False)
    if fam is not None:
        pd.concat(fam_tabs).to_csv(a.out_dir / "per_family.csv", index=False)
        pd.DataFrame(fam_sums).to_csv(a.out_dir / "per_family_summary.csv", index=False)
        pd.DataFrame(thr_rows).to_csv(a.out_dir / "threshold.csv", index=False)

    # ---- benign-only batch separability
    ben = y == 0; rng = np.random.default_rng(a.seed)
    i0, i1 = np.flatnonzero(ben & tr), np.flatnonzero(ben & te)
    i0 = rng.choice(i0, min(len(i0), a.batch_max_per_side), replace=False)
    i1 = rng.choice(i1, min(len(i1), a.batch_max_per_side), replace=False)
    idx = np.r_[i0, i1]; b = np.r_[np.zeros(len(i0)), np.ones(len(i1))].astype(int)
    batch_df = audit.benign_batch_separability(X[idx], b, n_perm=a.n_perm, seed=a.seed, n_jobs=a.n_jobs)
    batch_df.to_csv(a.out_dir / "batch.csv", index=False)
    comp = src_batch = None
    if src is not None:
        comp = audit.benign_source_composition(src[ben], batch[ben]); comp.to_csv(a.out_dir / "sources.csv", index=False)
        src_batch = audit.within_source_batch_separability(X[idx], b, src[idx], min_per_side=a.source_min_per_side,
                                                           n_perm=a.n_perm, seed=a.seed, n_jobs=a.n_jobs)
        src_batch.to_csv(a.out_dir / "batch_by_source.csv", index=False)

    # ---- LOFO on the training batch
    gap = None
    if a.lofo and fam is not None:
        ftr = fam[tr]; ytr = y[tr]; Xtr_all = X[tr]
        fams = pd.Series(ftr[ytr == 1]).value_counts().index[: a.lofo_max_families]
        ben_idx = np.flatnonzero(ytr == 0); kf = KFold(a.lofo_benign_folds, shuffle=True, random_state=a.seed)
        lofo_rows = []
        for f in fams:
            for k, (_, ben_te) in enumerate(kf.split(ben_idx)):
                te_idx = np.r_[np.flatnonzero((ytr == 1) & (ftr == f)), ben_idx[ben_te]]
                tr_idx = fit_rows(np.setdiff1d(np.arange(len(ytr)), te_idx), ytr, a.val_size)
                for model in a.models:
                    s, pred, _ = fit_score(model, 0, a.scaler, Xtr_all[tr_idx], ytr[tr_idx], Xtr_all[te_idx])
                    lofo_rows.append({"family": f, "benign_fold": k, "model": model, **confusion(ytr[te_idx], pred),
                                      "auroc": float(roc_auc_score(ytr[te_idx], s))})
            logger.info("LOFO family %s done", f)
        lofo = pd.DataFrame(lofo_rows); lofo.to_csv(a.out_dir / "lofo.csv", index=False)
        lofo_med = lofo.groupby("model")[["mcc", "auroc"]].median().reset_index()
        hold_med = holdout.groupby("model")[["mcc", "auroc"]].median().reset_index()
        gap = audit.lofo_vs_holdout_gap(lofo_med, hold_med, keys=("model",)); gap.to_csv(a.out_dir / "gap.csv", index=False)

    # ---- leave-k-families-out on the training batch (as many held-out families as the test)
    gap_k = k_used = None
    if a.lofo_k is not None and fam is not None:
        from joblib import Parallel, delayed
        ftr = fam[tr]; ytr = y[tr]; Xtr_all = X[tr]
        k_used = int(len(np.unique(fam[te & (y == 1)]))) if a.lofo_k == "match" else int(a.lofo_k)
        ms = [(m, s) for m in a.models for s in (range(a.seeds) if m in SEEDED_MODELS else [0])]
        rounds = list(audit.leave_k_families_out_rounds(ytr, ftr, k_used, a.lofo_k_iter, a.lofo_k_benign_folds))
        logger.info("leave-%d-families-out: %d rounds x %d model fits", k_used, len(rounds), len(ms))
        res = Parallel(n_jobs=a.n_jobs)(delayed(lkfo_fold)(Xtr_all, ytr, *r, ms, a.scaler, a.val_size) for r in rounds)
        lkfo = pd.DataFrame([row for fold in res for row in fold]); lkfo.to_csv(a.out_dir / "lkfo.csv", index=False)
        lk_med = lkfo.groupby("model")[["mcc", "recall", "fpr", "auroc"]].median().reset_index()
        hold_med = holdout.groupby("model")[["mcc", "recall", "fpr", "auroc"]].median().reset_index()
        gap_k = audit.lofo_vs_holdout_gap(lk_med, hold_med, keys=("model",), metrics=("mcc", "recall", "fpr", "auroc"))
        gap_k.columns = [c.replace("_lofo", "_lkfo") for c in gap_k.columns]
        gap_k.insert(1, "k", k_used); gap_k.to_csv(a.out_dir / "gap_k.csv", index=False)

    # ---- ablation against a matched random-removal null
    abl = None
    if a.removed_cols:
        spec = a.removed_cols
        removed = ([l.strip() for l in Path(spec).read_text().splitlines() if l.strip()] if Path(spec).is_file()
                   else [c.strip() for c in spec.split(",")])
        blocks = None
        if a.blocks:
            bdf = pd.read_csv(a.blocks); blocks = dict(zip(bdf["name"].astype(str), bdf["block"].astype(str)))
        # a column may be drawn only if it varies on the training side (constant columns are no-op removals);
        # "varies" must be min != max, not "has some zeros": dense continuous features have no zeros at all
        if sparse.issparse(Xtr):
            Xc = sparse.csc_matrix(Xtr); eligible = (Xc.max(axis=0).toarray().ravel() != Xc.min(axis=0).toarray().ravel())
        else:
            eligible = Xtr.max(axis=0) != Xtr.min(axis=0)

        def fit_eval(kept):
            _, pred, _ = fit_score(a.ablation_model, 0, a.scaler, Xtr[:, kept], y[fit_tr], Xte[:, kept])
            return confusion(y[te], pred)["mcc"]

        abl, draws = audit.matched_random_removal_null(fit_eval, names, removed, a.n_draws, a.seed, blocks=blocks,
                                                       match="block" if blocks else "none", eligible=eligible)
        abl["model"] = a.ablation_model; abl["full_mcc"] = float(holdout[(holdout.model == a.ablation_model) & (holdout.seed == 0)].mcc.iloc[0])
        pd.DataFrame([abl]).to_csv(a.out_dir / "ablation_null.csv", index=False); draws.to_csv(a.out_dir / "ablation_null_draws.csv", index=False)

    record(name=f"audit_split_{a.dataset_name}",
           purpose="Full Section 6.1 protocol on a user split: holdout scoring of the fixed-hyperparameter models, per-family "
                   "AUROC, threshold decomposition, duplicate/all-zero subgroup rates, benign-only batch test" +
                   (", within-source batch test" if a.source else "") + (", LOFO" if a.lofo else "") +
                   (f", leave-{k_used}-families-out (training batch only)" if k_used else "") +
                   (", matched random-removal null" if a.removed_cols else "") + ".",
           config_used={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           outputs=[str(a.out_dir / n) for n in ("holdout_metrics.csv", "subgroups.csv", "batch.csv")
                    + (("batch_by_source.csv",) if a.source else ())],
           notes="Every held-out row was scored once per model x seed; oracles in threshold.csv read the labels and are bounds.")

    # ---- report
    L = [f"# Audit report — {a.dataset_name}", "",
         f"Generated by `experiments/audit_split.py` in {(time.perf_counter() - t_start) / 60:.1f} min. "
         "Models use the manuscript's fixed hyperparameters; MCC/recall/FPR at the default decision rule.", "",
         "## Split", md_table(splits), "",
         "## Holdout (median over seeds)",
         md_table(holdout.groupby("model")[["mcc", "recall", "fpr", "auroc"]].median(), index=True), ""]
    if fam is not None:
        L += ["## Per-family AUROC (seed 0)", md_table(pd.DataFrame(fam_sums).set_index("model"), index=True), "",
              "## Threshold decomposition (median over seeds; oracles read the labels)",
              md_table(pd.DataFrame(thr_rows).groupby("model")[["mcc_deployed", "mcc_oracle_shared", "calibration_gain", "median_family_gain"]].median(), index=True), ""]
    L += ["## Duplicate feature vectors and all-zero rows (nothing fitted)", md_table(pd.DataFrame([dup])), "",
          "## Held-out subgroups (median over seeds; denominators n_malware / n_benign)",
          md_table(subgroups.groupby(["model", "group"])[["n_malware", "n_benign", "recall", "fpr"]].median(), index=True), "",
          "Reading: a gap between `seen_in_training_batch` and `not_seen` shows how much of the holdout score rests on "
          "vectors the model has literally seen; report `all_zero` rates with their benign denominator.", ""]
    L += ["## Benign-only batch separability (train batch vs held-out batch, benign rows only)",
          md_table(batch_df, floatfmt="{:.4f}"), "",
          "Reading: an AUROC near 0.5 with p > 0.05 means benign files of the two batches are indistinguishable; "
          "a high AUROC means any held-out score also measures the batch shift.", ""]
    if src_batch is not None:
        L += ["## Benign sources by batch", md_table(comp), "",
              "## Benign-only batch separability within each source", md_table(src_batch, floatfmt="{:.4f}"), "",
              "Reading: if the pooled AUROC is high but falls toward 0.5 within a source, the pooled test mostly detects "
              "a different mix of sources; if it stays high within a source, the batches differ beyond composition.", ""]
    if gap is not None:
        L += ["## LOFO (training batch) vs holdout", md_table(gap), ""]
    if gap_k is not None:
        L += [f"## Leave-{k_used}-families-out (training batch) vs holdout", md_table(gap_k), "",
              "Reading: this is the comparator that holds out as many families as the test under one decision rule; "
              "a gap that shrinks from LOFO to here comes from pooling families, not from the test partition.", ""]
    if abl is not None:
        L += ["## Ablation vs matched random removal", md_table(pd.DataFrame([abl])), "",
              "Reading: p_perm > 0.05 means the observed drop is not distinguishable from removing the same number of random columns.", ""]
    L += ["## Test access", f"See `manifest.json` ({json.load(open(a.out_dir / 'manifest.json'))['analyses'][-1]['run_index']} run(s) of this audit recorded)."]
    (a.out_dir / "audit_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    logger.info("wrote %s", a.out_dir / "audit_report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
