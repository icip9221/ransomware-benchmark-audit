"""T20 — Bootstrap confidence intervals for every headline number measured on the
Moreira test set (Phase 16, R1).

Why
---
The test set has 133 benign files. Every FPR/MCC in the manuscript is reported as a
point estimate; the §5.3 contrast "FPR 3.0% -> 9.0% without SURVIVOR" is 4 vs 12
files. This script attaches percentile-bootstrap intervals to those numbers.

Pre-registered design (fixed before the first run)
--------------------------------------------------
* Resampling: stratified by class (133 benign resampled with replacement among
  benign, 385 ransomware among ransomware), B = 2000 replicates,
  ``numpy.random.default_rng(20260922)``. The SAME 2000 index sets are used for
  every (view, model, seed) so intervals are paired across cells.
* Per replicate and per seed: MCC, recall, FPR from the FROZEN ``y_pred`` column
  (the decision rule the paper reports: probability 0.5 for rf/knn, margin 0 for
  the linear models and LightGBM — already applied in ``pipeline_holdout_m3.py``), and
  pooled AUROC from the frozen ``score`` column. Nothing is re-thresholded.
* Aggregation over seeds: median, exactly as the manuscript (per replicate we take
  the median over seeds, so the interval is for the reported seed-median).
* Interval: percentile 2.5 / 97.5. Point estimate = the reported seed-median on the
  original sample (must reproduce results/m3_results.csv).

Stage ``m3``       re-reads results/m3_predictions.csv (filter=none, 20 view x model
                   cells, all seeds). Re-read, nothing fitted, no test access
                   registration needed.
Stage ``ablation`` the ablation analyses p62 / t2 / t5 / t16 stored only per-seed
                   aggregates (results/m3_posthoc/*.csv), NOT per-sample predictions.
                   Rule: no refit. We therefore report "no per-sample predictions
                   stored" and, as the only interval computable from what exists,
                   a WILSON (binomial) interval on the seed-median FP count /133
                   and TP count /385. This is not a bootstrap and is labelled so.
                   Re-read, nothing fitted.
Stage ``opcode``   (R9) bootstrap CI for the three opcode rows of Table 4 from the saved T23
                   cross-validated probabilities (results/p16/t23_ngram_cv_probs.csv); re-read,
                   nothing fitted. Output t20_opcode_bootstrap.csv.
Stage ``batch``    results/p7 stores permutation draws but not the cross-validated
                   probabilities of T5. We re-run exactly the T5 estimator
                   (``_clf`` imported from rq3_batch_null_and_debug_ablation: RF 300
                   trees balanced / MaxAbs + L2 logreg, StratifiedKFold(5, shuffle,
                   random_state=0)) on BENIGN ONLY (1134 train-batch vs 133
                   test-batch) to recover the CV probabilities, assert the pooled
                   AUROC reproduces results/p7/t5_batch_null.csv to 3 decimals, save
                   the probabilities so this never has to be refit again, then
                   bootstrap (stratified by batch label, same B and seed). This
                   touches benign test rows -> registered as post-hoc
                   ``t20_batch_auroc_ci`` with used_for_model_selection=False.

Outputs (results/p16/, append-only)
  t20_m3_bootstrap.csv          view, model, metric, point, ci_lo, ci_hi, n_seeds, n_boot
  t20_ablation_fpr_wilson_by_filter.csv
                                source, config, filter, view, model, metric, k_median, n, point, ci_lo, ci_hi, note
                                (t20_ablation_fpr_wilson.csv, written before 2026-10-13, pooled the two
                                selection settings of t2 and is superseded; p62/t5 rows are identical)
  t20_batch_cv_probs.csv        view, classifier, row, y_batch, p
  t20_batch_bootstrap.csv       view, classifier, point, t5_observed, ci_lo, ci_hi, n_boot

Run
  .env/bin/python experiments/stats_bootstrap_intervals.py --stage all --n-boot 2000 --seed 20260922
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
from scipy import sparse
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from effdim.experiment import ResultsWriter
from effdim.metrics import wilson_ci

logger = logging.getLogger(__name__)

OUT_DIR = Path("results/p16")
N_BOOT = 2000
SEED = 20260922
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
MODELS = ["knn", "logreg", "linsvc", "rf", "lightgbm"]
N_BENIGN_TEST, N_RW_TEST = 133, 385

ABLATION_SOURCES = {
    "p62_header_ablation": ("results/m3_posthoc/p62_header_ablation.csv", ["full", "minus_SURVIVOR", "minus_ARCH", "minus_BOTH"]),
    "t5_header_debug_ablation": ("results/m3_posthoc/t5_header_debug_ablation.csv", None),
    "t2_combined4_ablation": ("results/m3_posthoc/t2_combined4_ablation.csv", None),
}


# ----------------------------------------------------------------------------- helpers
def stratified_boot_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) index matrix; each row resamples within class with replacement."""
    rng = np.random.default_rng(seed)
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    b0 = rng.choice(idx0, size=(n_boot, len(idx0)), replace=True)
    b1 = rng.choice(idx1, size=(n_boot, len(idx1)), replace=True)
    return np.concatenate([b0, b1], axis=1)


def confusion_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised MCC / recall / FPR for rows of predictions (B, n) vs a fixed y (n,)."""
    y = y.astype(bool)
    pred = pred.astype(bool)
    tp = (pred & y).sum(1).astype(float)
    fp = (pred & ~y).sum(1).astype(float)
    fn = (~pred & y).sum(1).astype(float)
    tn = (~pred & ~y).sum(1).astype(float)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / denom, 0.0)
    return {"mcc": mcc, "recall": tp / (tp + fn), "fpr": fp / (fp + tn)}


def auroc_rows(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Pooled AUROC per row of scores (B, n) against a fixed y (n,) via rank statistic."""
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    r = rankdata(scores, axis=1)
    return (r[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def percentile_ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


# ----------------------------------------------------------------------------- stage m3
def stage_m3(preds_path: Path, n_boot: int, seed: int) -> pd.DataFrame:
    preds = pd.read_csv(preds_path)
    preds = preds[preds["filter"] == "none"]
    m3 = pd.read_csv("results/m3_results.csv")
    m3 = m3[m3["filter"] == "none"]
    rows = []
    boot = None
    for view in VIEWS:
        for model in MODELS:
            cell = preds[(preds.view == view) & (preds.model == model)]
            seeds = sorted(cell.seed.unique())
            mats = [cell[cell.seed == s].sort_values("id") for s in seeds]
            ids = mats[0].id.to_numpy()
            assert all((m.id.to_numpy() == ids).all() for m in mats), "seed rows differ in ids"
            y = mats[0].y_true.to_numpy().astype(int)
            assert y.sum() == N_RW_TEST and len(y) - y.sum() == N_BENIGN_TEST
            if boot is None:
                boot = stratified_boot_indices(y, n_boot, seed)
            Y_pred = np.stack([m.y_pred.to_numpy().astype(int) for m in mats])   # (S, n)
            S = np.stack([m.score.to_numpy().astype(float) for m in mats])       # (S, n)
            # point estimates (seed-median on the original sample)
            full = {k: [] for k in ("mcc", "recall", "fpr", "auroc")}
            per_seed = {k: [] for k in full}
            for s in range(len(seeds)):
                cm = confusion_metrics(y, Y_pred[s][None, :])
                for k in ("mcc", "recall", "fpr"):
                    full[k].append(cm[k][0])
                full["auroc"].append(roc_auc_score(y, S[s]))
                yb = y[boot]                                                     # (B, n) resampled truth
                # y differs per replicate only through ordering; stratification keeps class counts fixed
                pb = Y_pred[s][boot]
                sb = S[s][boot]
                # confusion_metrics needs a fixed y; stratified rows all share the same class layout
                assert (yb == yb[0]).all()
                cmb = confusion_metrics(yb[0], pb)
                for k in ("mcc", "recall", "fpr"):
                    per_seed[k].append(cmb[k])
                per_seed["auroc"].append(auroc_rows(yb[0], sb))
            ref = m3[(m3.view == view) & (m3.model == model)]
            for k in ("mcc", "recall", "fpr", "auroc"):
                point = float(np.median(full[k]))
                med_b = np.median(np.stack(per_seed[k]), axis=0)               # (B,)
                lo, hi = percentile_ci(med_b)
                rows.append({"view": view, "model": model, "metric": k, "point": point, "ci_lo": lo, "ci_hi": hi,
                             "n_seeds": len(seeds), "n_boot": n_boot})
            # reproduction check against the committed M3 table
            if len(ref):
                # fpr_at_thr in m3_results is FPR at the validation-chosen FPR@1% threshold, not at the
                # default decision rule, so only MCC and AUROC are checkable here.
                for k, col in (("mcc", "mcc"), ("auroc", "auroc")):
                    mine = [r for r in rows if r["view"] == view and r["model"] == model and r["metric"] == k][0]["point"]
                    theirs = float(ref[col].median())
                    if abs(mine - theirs) > 5e-4:
                        raise SystemExit(f"{view}/{model} {k}: re-read {mine:.4f} != m3_results {theirs:.4f}")
            logger.info("  %-13s %-8s MCC %.3f [%.3f, %.3f]  FPR %.3f [%.3f, %.3f]", view, model,
                        rows[-4]["point"], rows[-4]["ci_lo"], rows[-4]["ci_hi"], rows[-2]["point"], rows[-2]["ci_lo"], rows[-2]["ci_hi"])
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage ablation
def stage_ablation() -> pd.DataFrame:
    rows = []
    for source, (path, keep) in ABLATION_SOURCES.items():
        path = Path(path)
        if not path.exists():
            logger.warning("%s missing — skipped", path)
            continue
        df = pd.read_csv(path)
        if keep is not None:
            df = df[df.config.isin(keep)]
        # t2 stores two selection settings (none, l1_lr) per config; p62/t5 have no selector column.
        # Before 2026-10-13 the grouping omitted the selector, pooling both settings of t2 (n_seeds = 20).
        if "filter" not in df:
            df = df.assign(filter="none")
        for (config, filt, view, model), g in df.groupby(["config", "filter", "view", "model"]):
            for metric, col, n in (("fpr", "fpr_goodware", N_BENIGN_TEST), ("recall", "recall_rw", N_RW_TEST)):
                ks = np.rint(g[col].to_numpy() * n).astype(int)
                k_med = int(np.rint(np.median(ks)))
                lo, hi = wilson_ci(k_med, n)
                rows.append({"source": source, "config": config, "filter": filt, "view": view, "model": model, "metric": metric,
                             "k_median": k_med, "n": n, "point": k_med / n, "ci_lo": lo, "ci_hi": hi, "n_seeds": len(g),
                             "note": "no per-sample predictions stored; Wilson 95% interval on the seed-median count (not a bootstrap)"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage batch
def stage_batch(n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from effdim.load import ViewLoader
    from effdim.posthoc import load_locked, record
    from experiments.rq3_batch_null_and_debug_ablation import _clf

    t5 = pd.read_csv("results/p7/t5_batch_null.csv")
    prob_rows, rows = [], []
    for vname in VIEWS:
        view = ViewLoader().load(vname)
        gw, gwt = view.y_tr == 0, view.y_te == 0
        if sparse.issparse(view.X_tr):
            X = sparse.vstack([sparse.csr_matrix(view.X_tr[gw]), sparse.csr_matrix(view.X_te[gwt])]).astype(np.float64)
        else:
            X = np.vstack([view.X_tr[gw], view.X_te[gwt]]).astype(np.float64)
        y = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        for name in ("rf", "logreg"):
            t0 = time.perf_counter()
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            p = cross_val_predict(_clf(name, 0), X, y, cv=cv, method="predict_proba")[:, 1]
            obs = float(roc_auc_score(y, p))
            ref = float(t5[(t5.view == vname) & (t5.classifier == name)].observed_auroc.iloc[0])
            if abs(obs - ref) > 5e-4:
                raise SystemExit(f"batch {vname}/{name}: reproduced AUROC {obs:.4f} != T5 {ref:.4f}")
            boot = stratified_boot_indices(y, n_boot, seed)
            aucs = auroc_rows(y[boot][0], p[boot])
            lo, hi = percentile_ci(aucs)
            rows.append({"view": vname, "classifier": name, "point": obs, "t5_observed": ref, "ci_lo": lo, "ci_hi": hi, "n_boot": n_boot,
                         "n_train_batch": int(gw.sum()), "n_test_batch": int(gwt.sum())})
            prob_rows += [{"view": vname, "classifier": name, "row": i, "y_batch": int(yy), "p": float(pp)} for i, (yy, pp) in enumerate(zip(y, p))]
            logger.info("  %-13s %-6s AUROC %.4f (T5 %.4f) [%.3f, %.3f]  %.0fs", vname, name, obs, ref, lo, hi, time.perf_counter() - t0)
    record(name="t20_batch_auroc_ci",
           purpose="Recover the cross-validated probabilities of the T5 benign-only batch-separability test (identical estimator, "
                   "folds and seed) to attach a stratified bootstrap 95% CI to the batch AUROC of Table 4. Benign rows only; "
                   "no detector fitted; no labels of ransomware families used.",
           config_used={"views": VIEWS, "classifiers": ["rf", "logreg"], "estimator": "experiments.rq3_batch_null_and_debug_ablation._clf",
                        "cv": "StratifiedKFold(5, shuffle=True, random_state=0)", "n_boot": n_boot, "bootstrap_seed": seed,
                        "locked_params_untouched": True, "locked": {v: load_locked()[v] for v in VIEWS if v in load_locked()}},
           outputs=["results/p16/t20_batch_bootstrap.csv", "results/p16/t20_batch_cv_probs.csv"],
           notes="Phase 16 R1. Reproduction of T5 observed AUROC asserted to 3 decimals before bootstrapping.")
    return pd.DataFrame(rows), pd.DataFrame(prob_rows)


# ----------------------------------------------------------------------------- stage opcode (R9)
def stage_opcode(n_boot: int, seed: int) -> pd.DataFrame:
    """Bootstrap CI for the opcode rows of Table 4 from the saved T23 cross-validated probabilities
    (results/p16/t23_ngram_cv_probs.csv; re-read, nothing fitted)."""
    pr = pd.read_csv("results/p16/t23_ngram_cv_probs.csv")
    rows = []
    for (v, clf), g in pr.groupby(["view", "classifier"]):
        g = g.sort_values("row"); y = g.y_batch.to_numpy(); p_ = g.p.to_numpy()
        ref = pd.read_csv(f"results/p16/t23_ngram_batch_{v}.csv").set_index("classifier").observed_auroc[clf]
        obs = float(roc_auc_score(y, p_)); assert abs(obs - ref) < 5e-4, (v, clf, obs, ref)
        boot = stratified_boot_indices(y, n_boot, seed)
        lo, hi = percentile_ci(auroc_rows(y[boot][0], p_[boot]))
        rows.append({"view": v, "classifier": clf, "point": obs, "t23_observed": float(ref), "ci_lo": lo, "ci_hi": hi, "n_boot": n_boot})
        logger.info("  %-6s %-6s AUROC %.4f [%.3f, %.3f]", v, clf, obs, lo, hi)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["m3", "ablation", "batch", "opcode", "all"], default="all")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    a = p.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    if a.stage in ("m3", "all"):
        logger.info("stage m3: stratified bootstrap B=%d seed=%d", a.n_boot, a.seed)
        df = stage_m3(a.predictions, a.n_boot, a.seed)
        ResultsWriter.write_summary(df, OUT_DIR / "t20_m3_bootstrap.csv")
        w = df[df.metric.isin(["mcc", "fpr"])].copy()
        w["cell"] = w.point.map("{:.3f}".format) + " [" + w.ci_lo.map("{:.3f}".format) + ", " + w.ci_hi.map("{:.3f}".format) + "]"
        print("\n=== M3 (filter=none): seed-median point [95% bootstrap CI] ===")
        print(w.pivot(index=["view", "model"], columns="metric", values="cell").to_string())

    if a.stage in ("ablation", "all"):
        df = stage_ablation()
        ResultsWriter.write_summary(df, OUT_DIR / "t20_ablation_fpr_wilson_by_filter.csv")
        print("\n=== Ablations: no per-sample predictions stored -> Wilson interval on seed-median count ===")
        show = df[df.metric == "fpr"][["source", "config", "view", "model", "k_median", "n", "point", "ci_lo", "ci_hi"]]
        print(show.round(3).to_string(index=False))
        h = df[(df.source == "p62_header_ablation") & (df.view == "header") & (df.model == "rf") & (df.metric == "fpr")].set_index("config")
        if {"full", "minus_SURVIVOR"} <= set(h.index):
            f, m = h.loc["full"], h.loc["minus_SURVIVOR"]
            print(f"\nheader+RF FPR: full {f.point:.3f} [{f.ci_lo:.3f}, {f.ci_hi:.3f}] vs minus_SURVIVOR {m.point:.3f} [{m.ci_lo:.3f}, {m.ci_hi:.3f}]"
                  f" -> intervals {'OVERLAP' if f.ci_hi >= m.ci_lo else 'do not overlap'}")

    if a.stage == "opcode":
        df = stage_opcode(a.n_boot, a.seed)
        ResultsWriter.write_summary(df, OUT_DIR / "t20_opcode_bootstrap.csv")
        print(df.round(4).to_string(index=False))

    if a.stage in ("batch", "all"):
        logger.info("stage batch: refitting the T5 estimator on benign rows only (registered post-hoc)")
        df, probs = stage_batch(a.n_boot, a.seed)
        ResultsWriter.write_summary(probs, OUT_DIR / "t20_batch_cv_probs.csv")
        ResultsWriter.write_summary(df, OUT_DIR / "t20_batch_bootstrap.csv")
        print("\n=== Benign-only batch AUROC (Table 4) with 95% bootstrap CI ===")
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
