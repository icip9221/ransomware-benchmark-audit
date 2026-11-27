"""T16 — ablation curve against a matched random null (Phase 13; work package 2).

Section 5.5 removes one pre-registered set of 30 artifact columns and reports one
point. That answers "does removing these particular columns hurt?" but not the
question the paper actually needs: **is there any amount of column removal that
takes the collection signal out without taking the detector with it?** One point
cannot show a trade-off; a curve can.

For each configuration we measure two things at once, which is the whole design:

  what it costs   macro and worst per-family AUROC on the held-out families, and
                  pooled MCC -- does removing columns break unseen-family detection?
  what it buys    residual benign-only batch AUROC on the surviving columns --
                  does it actually remove the confounder? (the T9 measurement)

Plotted against each other these give a Pareto front. If no configuration reaches
the lower-left corner -- batch AUROC near 0.5 while per-family AUROC holds -- then
the collection signal is not separable from the signal the detector uses, which is
a far stronger statement than "this particular blacklist did not work".

**The null is not optional, and Section 5.5 is why.** Because L1-LR is re-fitted
after each drop, two configurations never hold the same features, so any movement
confounds "these columns mattered" with "this configuration is unstable under any
perturbation". Every ablation size therefore gets its own matched random null,
drawn with the same per-block composition, so each point on the curve is read
against what an arbitrary drop of that size does.

Wave-predictive columns are ranked on **benign samples only** (train-batch against
test-batch goodware, univariate AUROC), which uses no family label and no detector,
and the ranking is fixed before any held-out evaluation.

Pre-registration (fixed before the first run; mirrors t10):

  View            combined4, filter l1_lr, locked k -- identical to p65/t10.
  Models          rf (highest held-out MCC), logreg (linear), knn (the cosine
                  exception of Section 5.2). Three, not five, to bound cost.
  Configurations  A0 none; A1 the 30 pre-registered artifact columns; A2/A3/A4 the
                  top 10/30/50 wave-predictive columns; A5 all import-derived
                  columns (the DLL and API blocks).
  Null            N_DRAWS matched random sets at each of sizes 10, 30 and 50,
                  same per-block composition as the corresponding wave-top set,
                  candidates restricted to columns that vary on train and never
                  including a column from the set being tested.
  Reported        per configuration: pooled MCC, macro/median/worst per-family
                  AUROC, residual benign batch AUROC, and the one-sided p-value
                  of each against its size-matched null.

Test-set budget: this adds 6 x 3 x seeds configuration evaluations plus
3 x N_DRAWS x 3 x seeds null evaluations. Nothing is selected from the null --
it exists only to calibrate the curve, as in t10 -- but the count is large and is
declared in the inventory rather than buried.

Outputs: results/p13/t16_configs.csv      (per configuration x model x seed)
         results/p13/t16_null.csv         (per draw x model x seed)
         results/p13/t16_summary.csv      (the curve: cost against benefit)
         results/p13/t16_wave_ranking.csv (the benign-only column ranking)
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

from effdim.experiment import ResultsWriter
from effdim.load import COMBINED_VIEW, ViewData, ViewLoader, combined_blocks
from effdim.metrics import auroc, decision_scores, mcc
from effdim.models import cast_for_model, make_model
from effdim.posthoc import load_locked, record
from experiments.pipeline_lofo_m1 import PREP_SEED
from effdim.load import COMBINED_SEP
from experiments.rq4_combined_view import build_prep
from experiments.rq4_combined_artifact_ablation import drop_columns, exclusion_groups

logger = logging.getLogger(__name__)

FILTER = "l1_lr"
MODELS = ("rf", "logreg", "knn")
SIZES = (10, 30, 50)
N_DRAWS = 100
DRAW_SEED = 20260917


def wave_ranking(view: ViewData) -> pd.DataFrame:
    """Rank columns by how well each separates the two collection batches, using
    goodware only. No family label, no detector, no ransomware row is involved."""
    gw_tr = view.y_tr == 0
    gw_te = view.y_te == 0
    X = np.vstack([np.asarray(view.X_tr[gw_tr].todense()) if hasattr(view.X_tr, "todense")
                   else view.X_tr[gw_tr],
                   np.asarray(view.X_te[gw_te].todense()) if hasattr(view.X_te, "todense")
                   else view.X_te[gw_te]])
    y = np.r_[np.zeros(int(gw_tr.sum())), np.ones(int(gw_te.sum()))]
    scores = []
    for j in range(X.shape[1]):
        c = X[:, j]
        a = 0.5 if c.max() == c.min() else roc_auc_score(y, c)
        scores.append(max(a, 1 - a))
    d = pd.DataFrame({"column": view.cols, "batch_auroc": scores})
    return d.sort_values("batch_auroc", ascending=False).reset_index(drop=True)


def residual_batch_auroc(view: ViewData) -> float:
    """Benign-only batch separability on whatever columns this view still has."""
    gw_tr, gw_te = view.y_tr == 0, view.y_te == 0
    Xtr = view.X_tr[gw_tr]
    Xte = view.X_te[gw_te]
    X = np.vstack([np.asarray(Xtr.todense()) if hasattr(Xtr, "todense") else Xtr,
                   np.asarray(Xte.todense()) if hasattr(Xte, "todense") else Xte])
    y = np.r_[np.zeros(X.shape[0] - int(gw_te.sum())), np.ones(int(gw_te.sum()))].astype(int)
    pipe = Pipeline([("s", MaxAbsScaler()),
                     ("c", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                  random_state=DRAW_SEED, n_jobs=-1))])
    cv = StratifiedKFold(5, shuffle=True, random_state=DRAW_SEED)
    p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return float(roc_auc_score(y, p))


def evaluate(view: ViewData, locked: dict, k: int, seeds: int) -> list[dict]:
    """M3 evaluation identical to p65_combined4.run_m3, plus per-family AUROC."""
    fit_idx, _ = train_test_split(np.arange(len(view.y_tr)), test_size=0.15,
                                  random_state=PREP_SEED, stratify=view.y_tr)
    prep = build_prep(FILTER, combined_blocks(view.cols), locked, k)
    prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx])
    n_kept = int(prep.named_steps["selector"].mask_.sum())
    X_fit, X_te = prep.transform(view.X_tr[fit_idx]), prep.transform(view.X_te)
    gw = view.y_te == 0
    fams = sorted(set(view.fam_te[~gw]))
    rows = []
    for model in MODELS:
        for seed in range(seeds):
            clf = make_model(model, seed=seed)
            clf.fit(cast_for_model(X_fit, model), view.y_tr[fit_idx])
            Xt = cast_for_model(X_te, model)
            y_pred, s = clf.predict(Xt), decision_scores(clf, Xt)
            per_fam = []
            for f in fams:
                m = (~gw) & (view.fam_te == f)
                yy = np.r_[np.zeros(int(gw.sum())), np.ones(int(m.sum()))]
                ss = np.r_[s[gw], s[m]]
                per_fam.append(float(roc_auc_score(yy, ss)))
            per_fam = np.asarray(per_fam)
            rows.append({
                "model": model, "seed": seed, "n_cols_kept": n_kept,
                "mcc": mcc(view.y_te, y_pred), "auroc_pooled": auroc(view.y_te, s),
                "auroc_family_macro": float(per_fam.mean()),
                "auroc_family_median": float(np.median(per_fam)),
                "auroc_family_worst": float(per_fam.min()),
                "fpr_goodware": float(y_pred[gw].mean()),
            })
    return rows


def matched_random(view: ViewData, forbidden: set[str], size: int, template: list[str],
                   n_draws: int, rng: np.random.Generator) -> list[list[str]]:
    """Random column sets with the same per-block composition as `template`."""
    varying = set(np.asarray(view.cols)[np.asarray(
        (view.X_tr != 0).sum(axis=0)).ravel() > 0].tolist())
    block = lambda c: c.split(COMBINED_SEP)[0]
    want = pd.Series([block(c) for c in template]).value_counts().to_dict()
    pool = {b: sorted(c for c in view.cols
                      if block(c) == b and c in varying and c not in forbidden)
            for b in want}
    out = []
    for _ in range(n_draws):
        pick = []
        for b, n in want.items():
            pick += list(rng.choice(pool[b], min(n, len(pool[b])), replace=False))
        out.append(pick)
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-draws", type=int, default=N_DRAWS)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("results/p13"))
    p.add_argument("--configs-only", action="store_true", help="skip the null (fast preview)")
    args = p.parse_args(argv)

    locked = load_locked()
    k = sum(locked[v]["k"] for v in ("header", "imported_dll", "function_call", "entropy"))
    view = ViewLoader().load(COMBINED_VIEW)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rank = wave_ranking(view)
    rank.to_csv(args.out_dir / "t16_wave_ranking.csv", index=False)
    logger.info("wave ranking: top column %s at %.4f", rank.column.iloc[0], rank.batch_auroc.iloc[0])

    groups = exclusion_groups()
    imports = [c for c in view.cols if c.split(COMBINED_SEP)[0] in ("imported_dll", "function_call")]
    CONFIGS = {
        "A0_none": [],
        "A1_artifact30": groups["minus_BOTH"],
        "A2_wave10": rank.column.head(10).tolist(),
        "A3_wave30": rank.column.head(30).tolist(),
        "A4_wave50": rank.column.head(50).tolist(),
        "A5_imports": imports,
    }

    rows, t0 = [], time.perf_counter()
    for name, cols in CONFIGS.items():
        v = drop_columns(view, cols) if cols else view
        rb = residual_batch_auroc(v)
        for r in evaluate(v, locked, k, args.seeds):
            rows.append({"config": name, "n_dropped": len(cols), "residual_batch_auroc": rb, **r})
        logger.info("  %-14s dropped=%4d  residual batch AUROC=%.4f  (%.1f min)",
                    name, len(cols), rb, (time.perf_counter() - t0) / 60)
    cfg = pd.DataFrame(rows)
    ResultsWriter.write_summary(cfg, args.out_dir / "t16_configs.csv")

    null_rows = []
    if not args.configs_only:
        rng = np.random.default_rng(DRAW_SEED)
        for size in SIZES:
            template = rank.column.head(size).tolist()
            forbidden = set(template) | set(groups["minus_BOTH"])
            for i, cols in enumerate(matched_random(view, forbidden, size, template,
                                                    args.n_draws, rng)):
                v = drop_columns(view, cols)
                rb = residual_batch_auroc(v)
                for r in evaluate(v, locked, k, args.seeds):
                    null_rows.append({"size": size, "draw": i, "residual_batch_auroc": rb, **r})
                if (i + 1) % 10 == 0:
                    logger.info("  null size=%d  draw %3d/%d  (%.1f min)",
                                size, i + 1, args.n_draws, (time.perf_counter() - t0) / 60)
        ResultsWriter.write_summary(pd.DataFrame(null_rows), args.out_dir / "t16_null.csv")

    # median over seeds; `seed` itself must not survive into the summary
    summary = (cfg.drop(columns=["seed"])
               .groupby(["config", "n_dropped", "model"]).median(numeric_only=True).reset_index())
    if null_rows:
        nd = pd.DataFrame(null_rows)
        pv = []
        for (name, n_dropped, model), g in summary.groupby(["config", "n_dropped", "model"]):
            size = min(SIZES, key=lambda s: abs(s - n_dropped)) if n_dropped else None
            if size is None or n_dropped == 0:
                pv.append(np.nan); continue
            draws = nd[(nd["size"] == size) & (nd.model == model)].groupby("draw").mcc.median()
            obs = float(g.mcc.iloc[0])
            pv.append((1 + int((draws <= obs).sum())) / (1 + len(draws)))
        summary["p_vs_matched_null"] = pv
    ResultsWriter.write_summary(summary, args.out_dir / "t16_summary.csv")
    print(summary.round(4).to_string(index=False))

    record(
        name="t16_ablation_curve",
        purpose="Phase 13 / work package 2: the ablation curve. Six column-removal configurations "
                f"x {list(MODELS)} x {args.seeds} seeds on combined4 + l1_lr, each scored on the "
                f"held-out set, against size-matched random nulls of {args.n_draws} draws at removal "
                f"sizes {list(SIZES)}.",
        config_used={"view": COMBINED_VIEW, "filter": FILTER, "models": list(MODELS),
                     "seeds": args.seeds, "null_draws_per_size": args.n_draws,
                     "null_sizes": list(SIZES), "prep_seed": PREP_SEED,
                     "locked_params": load_locked()},
        outputs=[str(args.out_dir / n) for n in
                 ("t16_configs.csv", "t16_null.csv", "t16_summary.csv", "t16_wave_ranking.csv")],
        notes="Control and ablation only; no configuration is selected from it.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
