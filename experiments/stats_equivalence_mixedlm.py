"""T19 — equivalence tests and a mixed-effects model (Phase 15).

Three gaps between what the supervisor's plan specified and what was run. Each is
a place where the analysis so far says "not significant", which is not the same
claim as "equivalent to zero" and is much weaker than what the data can support.

**1. Equivalence (TOST) on the principal negative results.** A non-significant
paired test is consistent with no effect and with an effect too small to detect.
Two one-sided tests at a pre-declared margin separate them: rejecting both
concludes the effect is inside +/- delta. The plan fixes the margins, so they are
not chosen after seeing the data: delta_MCC = 0.03 and delta_AUROC = 0.02.

Applied to the two results the paper actually leans on:

  RQ3, "removing dead features does not help". Per (view, model, filter), the
  paired MCC difference against no filtering, one value per held-out family
  (n = 25) so the inferential unit is the family as Section 4.7 requires.

  T13, "training diversity measures to zero". Leg B compares one held-out family
  scored under a model trained on 24 families against the same family under 10,
  and reports a median AUROC difference of -0.0001. Equivalence would turn that
  from "we found nothing" into "any effect is smaller than 0.02 AUROC".

**2. A mixed-effects model for the wave-transfer question.** Section 5.8 uses
per-family correlations with a family-block bootstrap, which is a crude stand-in
for the model the plan specifies. Fitted here as written:

    score_i = b0 + b1*wave_i + b2*size_i + b3*entropy_i + b4*imports_i
              + u_family(i) + eps_i

on the header view, the only one where the wave score passes its transfer
control. The model uses held-out ransomware only, and the detector's scores come
from the frozen predictions. Because `score` is a probability for two models and
an unbounded margin for the others, it is rank-transformed within model before
fitting, so b1 is interpretable across models and not dominated by the outliers
of the linear ones.

**3. More permutations for the benign-only batch test.** The published figure
rests on 200 shuffles, where the smallest attainable p-value is 1/201 = 0.005;
the claim is at the floor of its own resolution. `--n-perm` reruns it with as many
as runtime allows and reports the empirical p-value with its draw count.

Pure re-read for parts 1 and 2 (frozen e3 logs, t13 output, m3 predictions, and
held-out features already read by T18). Part 3 refits only benign-vs-benign batch
classifiers, which involve no ransomware row, no family and no detector.

Outputs: results/p15/t19_tost.csv
         results/p15/t19_mixedlm.csv
         results/p15/t19_batch_perm.csv   (--n-perm only)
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
import scipy.sparse as sp
from scipy import stats

from effdim.load import ViewLoader

logger = logging.getLogger(__name__)

DELTA_MCC = 0.03
DELTA_AUROC = 0.02
SEED = 20260918


def tost(x: np.ndarray, delta: float) -> dict:
    """Two one-sided t-tests for equivalence of mean(x) to zero within +/- delta."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": np.nan, "p_tost": np.nan, "equivalent": False}
    se = x.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return {"n": n, "mean": float(x.mean()), "p_tost": 0.0,
                "equivalent": bool(abs(x.mean()) < delta)}
    p_lo = stats.t.sf((x.mean() + delta) / se, df=n - 1)      # H0: mu <= -delta
    p_hi = stats.t.cdf((x.mean() - delta) / se, df=n - 1)     # H0: mu >= +delta
    p = float(max(p_lo, p_hi))
    ci = stats.t.interval(0.90, n - 1, loc=x.mean(), scale=se)
    return {"n": n, "mean": float(x.mean()), "ci90_lo": float(ci[0]), "ci90_hi": float(ci[1]),
            "p_tost": p, "equivalent": bool(p < 0.05)}


def rq3_family_deltas(e3_dir: Path, views, filters, models) -> pd.DataFrame:
    """Per-family paired MCC difference (filter - none), seeds averaged first."""
    rows = []
    for v in views:
        for m in models:
            b = e3_dir / f"{v}_none_{m}.csv"
            if not b.exists():
                continue
            nb = (pd.read_csv(b).dropna(subset=["mcc"])
                  .groupby(["held_family", "gw_fold"]).mcc.mean()
                  .groupby("held_family").mean())
            for f in filters:
                fp = e3_dir / f"{v}_{f}_{m}.csv"
                if not fp.exists():
                    continue
                nf = (pd.read_csv(fp).dropna(subset=["mcc"])
                      .groupby(["held_family", "gw_fold"]).mcc.mean()
                      .groupby("held_family").mean())
                common = nb.index.intersection(nf.index)
                for fam in common:
                    rows.append({"view": v, "model": m, "filter": f, "family": int(fam),
                                 "delta_mcc": float(nf[fam] - nb[fam])})
    return pd.DataFrame(rows)


def run_tost(out_dir: Path) -> pd.DataFrame:
    views = ["header", "entropy", "imported_dll", "function_call"]
    filters = ["df_topk", "var_topk", "chi2_topk", "mi_topk", "l1_lr", "mfs", "oracle_a"]
    models = ["knn", "lightgbm", "linsvc", "logreg", "rf"]
    d = rq3_family_deltas(Path("results/e3"), views, filters, models)
    rows = []
    if not d.empty:
        for (v, m, f), g in d.groupby(["view", "model", "filter"]):
            r = tost(g.delta_mcc.to_numpy(), DELTA_MCC)
            rows.append({"result": "RQ3 filter vs none", "unit": "held-out family",
                         "metric": "MCC", "delta": DELTA_MCC,
                         "cell": f"{v}/{m}/{f}", **r})
    t13 = Path("results/p8/t13_pooling_isolation.csv")
    if t13.exists():
        t = pd.read_csv(t13)
        # Leg B contrasts two training regimes on separate rows; Leg A contrasts
        # per-family against pooled evaluation within one row. Different shapes,
        # same paired quantity.
        b = t[t.leg == "B_traindiv"]
        if not b.empty:
            piv = b.pivot_table(index=["view", "iter", "model"], columns="regime",
                                values="auroc", aggfunc="mean")
            if piv.shape[1] == 2:
                rows.append({"result": "T13 Leg B training diversity",
                             "unit": "draw x view x model", "metric": "AUROC",
                             "delta": DELTA_AUROC, "cell": "all",
                             **tost((piv["train10"] - piv["train24"]).to_numpy(), DELTA_AUROC)})
        a = t[t.leg == "A_pooling"].dropna(subset=["perfam_auroc_median", "pooled_auroc"])
        if not a.empty:
            rows.append({"result": "T13 Leg A pooling", "unit": "draw x view x model",
                         "metric": "AUROC", "delta": DELTA_AUROC, "cell": "all",
                         **tost((a.perfam_auroc_median - a.pooled_auroc).to_numpy(), DELTA_AUROC)})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "t19_tost.csv", index=False)
    return out


def run_mixedlm(out_dir: Path) -> pd.DataFrame:
    from statsmodels.regression.mixed_linear_model import MixedLM
    from experiments.rq4_wave_transfer import wave_scores, covariates, dense

    loader = ViewLoader()
    view = loader.load("header")
    s_wave, _, ctrl = wave_scores(view)
    ids = np.asarray(view.ids_te)[view.y_te == 1]
    cov = covariates(loader, ids)
    dll = loader.load("imported_dll")
    n_imp = pd.Series(dense(dll.X_te).sum(1), index=np.asarray(dll.ids_te))
    cov["n_imports"] = n_imp.reindex(ids).to_numpy()
    cov["wave"] = s_wave
    cov = cov.set_index("id")

    pred = pd.read_csv("results/m3_predictions.csv")
    pred = pred[(pred["filter"] == "none") & (pred.view == "header") & (pred.y_true == 1)]
    rows = []
    for model, g in pred.groupby("model"):
        g = g.groupby("id").agg(score=("score", "mean"), family=("family", "first"))
        d = cov.join(g, how="inner").dropna()
        # `score` is a probability for some models and an unbounded margin for others,
        # so it is ranked within model; b1 is then comparable across models.
        d = d.assign(y=stats.rankdata(d.score) / len(d))
        for c in ("wave", "size", "entropy", "n_imports"):
            s = d[c].std()
            d[c + "_z"] = (d[c] - d[c].mean()) / (s if s else 1)
        try:
            fit = MixedLM.from_formula("y ~ wave_z + size_z + entropy_z + n_imports_z",
                                       groups="family", data=d).fit()
            rows.append({"model": model, "n": len(d), "n_families": d.family.nunique(),
                         "beta_wave": float(fit.params.get("wave_z", np.nan)),
                         "se_wave": float(fit.bse.get("wave_z", np.nan)),
                         "p_wave": float(fit.pvalues.get("wave_z", np.nan)),
                         "beta_entropy": float(fit.params.get("entropy_z", np.nan)),
                         "p_entropy": float(fit.pvalues.get("entropy_z", np.nan)),
                         "family_var": float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size else np.nan,
                         "converged": bool(fit.converged)})
        except Exception as e:  # noqa: BLE001
            logger.warning("MixedLM failed for %s: %s", model, e)
            rows.append({"model": model, "n": len(d), "converged": False})
    out = pd.DataFrame(rows)
    out["transfer_control_header"] = ctrl
    out.to_csv(out_dir / "t19_mixedlm.csv", index=False)
    return out


def run_batch_perm(out_dir: Path, n_perm: int) -> pd.DataFrame:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MaxAbsScaler

    loader = ViewLoader()
    rng = np.random.default_rng(SEED)
    rows = []
    for v in ("header", "entropy", "imported_dll", "function_call"):
        view = loader.load(v)
        a, b = view.y_tr == 0, view.y_te == 0
        X = np.vstack([dense_(view.X_tr[a]), dense_(view.X_te[b])])
        y = np.r_[np.zeros(int(a.sum())), np.ones(int(b.sum()))]
        mk = lambda: Pipeline([("s", MaxAbsScaler()),
                               ("c", RandomForestClassifier(n_estimators=300,
                                                            class_weight="balanced",
                                                            random_state=SEED, n_jobs=-1))])
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        obs = roc_auc_score(y, cross_val_predict(mk(), X, y, cv=cv,
                                                 method="predict_proba", n_jobs=1)[:, 1])
        draws = []
        for i in range(n_perm):
            yp = rng.permutation(y)
            draws.append(roc_auc_score(yp, cross_val_predict(mk(), X, yp, cv=cv,
                                                             method="predict_proba",
                                                             n_jobs=1)[:, 1]))
            if (i + 1) % 250 == 0:
                logger.info("  %s: %d/%d", v, i + 1, n_perm)
        draws = np.asarray(draws)
        rows.append({"view": v, "observed_auroc": float(obs), "n_perm": n_perm,
                     "null_mean": float(draws.mean()), "null_sd": float(draws.std()),
                     "null_max": float(draws.max()),
                     "p_perm": (1 + int((draws >= obs).sum())) / (1 + n_perm)})
        logger.info("%s observed=%.4f null_max=%.4f p=%.5f", v, obs, draws.max(), rows[-1]["p_perm"])
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "t19_batch_perm.csv", index=False)
    return out


def dense_(X):
    return np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("results/p15"))
    p.add_argument("--n-perm", type=int, default=0,
                   help="rerun the benign batch test with this many shuffles (0 = skip)")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t = run_tost(args.out_dir)
    if not t.empty:
        rq3 = t[t.result == "RQ3 filter vs none"]
        print(f"TOST, RQ3 (delta_MCC = {DELTA_MCC}): "
              f"{int(rq3.equivalent.sum())}/{len(rq3)} cells equivalent to zero")
        print(t[t.result != "RQ3 filter vs none"].round(4).to_string(index=False))

    m = run_mixedlm(args.out_dir)
    print()
    print(m.round(4).to_string(index=False))

    if args.n_perm:
        # TOST and MixedLM above re-read frozen result files and fit nothing on the
        # held-out set. This branch does: it fits the benign-only batch classifier on
        # train-benign vs test-benign rows, once for the observed value and once per
        # permutation. So it -- and only it -- registers, on the same footing as
        # t9_residual_batch and t18_wave_transfer.
        from effdim.posthoc import load_locked, record
        print()
        print(run_batch_perm(args.out_dir, args.n_perm).round(5).to_string(index=False))
        record(
            name="t19_batch_perm",
            purpose=f"Re-run the benign-only collection-batch test with {args.n_perm} permutations "
                    "instead of 199, so the reported p-value is no longer pinned at the floor of its "
                    "own resolution. Fits MaxAbsScaler + RandomForest(300) under 5-fold "
                    "cross_val_predict on train-benign vs test-benign rows, per view.",
            config_used={"views": ["header", "entropy", "imported_dll", "function_call"],
                         "scaler": "MaxAbsScaler",
                         "clf": "RandomForestClassifier(n_estimators=300, class_weight=balanced)",
                         "cv": "StratifiedKFold(5, shuffle=True)", "seed": SEED,
                         "n_perm": args.n_perm,
                         "labels_used": "benign build membership only",
                         "locked_params": load_locked()},
            outputs=[str(args.out_dir / "t19_batch_perm.csv")],
            notes="No ransomware label is used anywhere; the classifier separates the two collection "
                  "builds using benign samples only. Nothing is selected from the output.",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
