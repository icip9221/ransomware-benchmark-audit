"""T10 — random-column-drop null for the combined4 artifact ablation (Phase 8; second-audit A1).

T2 removed 30 pre-registered artifact/batch columns from combined4 and observed
`l1_lr + rf` fall from M3 MCC 0.9366 to 0.6865, which the report reads as "the
random forest's high score depends on the artifact columns". That reading has no
control: because `l1_lr` is **re-fitted** after the drop, the compared
configurations do not hold the same features at all (428 vs 283 / 252 / 301
columns), so the comparison confounds "these 30 columns were load-bearing" with
"this configuration is unstable when its feature set is perturbed at all".

This script supplies the missing null. It drops **30 random columns with the same
per-block counts as T2's `minus_BOTH`** (header 15, entropy 5, imported_dll 5,
function_call 5), drawn from columns that actually vary on train and excluding
the real artifact columns, and repeats N_DRAWS times. The observed T2/P6.5 values
are read from the existing frozen artifacts rather than recomputed, so this run
adds exactly ``N_DRAWS`` test evaluations and no re-measurement of the originals.

Pre-registration (fixed before the first run, audit report Sec. 10 item P0-3):

  N_DRAWS = 50 per null, seed 20260915, two nulls (uniform within block, and
  matched on train document frequency), per-block counts copied from
  `minus_BOTH`, models {rf, lightgbm} x 10 seeds, filter l1_lr, protocol
  identical to p65_combined4.run_m3. Reported statistic: the one-sided p-value
  P(random draw median MCC <= observed median MCC), computed as
  (1 + #{draws <= observed}) / (1 + N_DRAWS).

  Decision rule: if p > 0.05 for `minus_BOTH`, the sentence "the random forest's
  score depends on the artifact columns" is NOT supported and must be replaced by
  a statement about instability under feature-set perturbation.

This is a control, not a search: no configuration is selected from its output.

Outputs: results/p8/t10_ablation_null.csv (per draw x model x seed),
         results/p8/t10_ablation_null_summary.csv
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
from sklearn.model_selection import train_test_split

from effdim.experiment import ResultsWriter
from effdim.load import COMBINED_VIEW, ViewLoader, combined_blocks, view_of_column
from effdim.metrics import auroc, decision_scores, mcc
from effdim.models import cast_for_model, make_model
from effdim.posthoc import load_locked, record
from experiments.pipeline_lofo_m1 import PREP_SEED
from experiments.rq4_combined_view import build_prep
from experiments.rq4_combined_artifact_ablation import drop_columns, exclusion_groups

logger = logging.getLogger(__name__)

N_DRAWS = 50
DRAW_SEED = 20260915
NULLS = ("uniform", "df_matched")
MODELS = ("rf", "lightgbm")
FILTER = "l1_lr"
T2_M3 = Path("results/m3_posthoc/t2_combined4_ablation.csv")
P65_M3 = Path("results/m3_posthoc/p65_combined4.csv")


def evaluate(view, locked: dict, k: int, seeds: int) -> list[dict]:
    """One M3 evaluation of combined4 + l1_lr, identical to p65_combined4.run_m3."""
    fit_idx, _val_idx = train_test_split(
        np.arange(len(view.y_tr)), test_size=0.15, random_state=PREP_SEED, stratify=view.y_tr
    )
    prep = build_prep(FILTER, combined_blocks(view.cols), locked, k)
    prep.fit(view.X_tr[fit_idx], view.y_tr[fit_idx])
    n_kept = int(prep.named_steps["selector"].mask_.sum())
    X_fit, X_te = prep.transform(view.X_tr[fit_idx]), prep.transform(view.X_te)
    gw = view.y_te == 0
    rows = []
    for model in MODELS:
        for seed in range(seeds):
            clf = make_model(model, seed=seed)
            clf.fit(cast_for_model(X_fit, model), view.y_tr[fit_idx])
            Xt = cast_for_model(X_te, model)
            y_pred, scores = clf.predict(Xt), decision_scores(clf, Xt)
            rows.append({
                "model": model, "seed": seed, "n_cols_kept": n_kept,
                "mcc": mcc(view.y_te, y_pred), "auroc": auroc(view.y_te, scores),
                "fpr_goodware": float(y_pred[gw].mean()), "recall_rw": float(y_pred[~gw].mean()),
            })
    return rows


def random_drops(view, n_draws: int, seed: int, kind: str = "uniform",
                 n_neighbours: int = 20) -> list[list[str]]:
    """``n_draws`` column sets matching minus_BOTH's per-block counts.

    Candidates are restricted to columns that vary on train (a constant column is
    a no-op to drop, and including them would bias the null towards "no effect")
    and exclude the real artifact columns, so a draw can never accidentally
    reproduce part of the tested group.

    Two nulls, because they answer slightly different questions:

    - ``"uniform"``: sample uniformly within the block. Most combined4 columns are
      rare, so a uniform draw tends to remove low-prevalence columns and is
      therefore a *conservative* null — it makes random drops look more harmless
      than the real one, which inflates the apparent significance of the observed
      collapse. A non-significant result under this null is non-significant a
      fortiori.
    - ``"df_matched"``: for each real dropped column, sample a replacement from
      the ``n_neighbours`` columns of the same block whose train document
      frequency is closest to it. This controls for prevalence, which is the
      obvious objection to the uniform null.
    """
    drop = exclusion_groups()["minus_BOTH"]
    per_block: dict[str, int] = {}
    for c in drop:
        per_block[view_of_column(c)] = per_block.get(view_of_column(c), 0) + 1
    logger.info("per-block counts copied from minus_BOTH: %s (total %d); null=%s",
                per_block, len(drop), kind)

    nnz = np.asarray((view.X_tr.tocsc() != 0).sum(axis=0)).ravel()
    df = nnz / view.X_tr.shape[0]
    varying = (nnz > 0) & (nnz < view.X_tr.shape[0])
    labels = np.array([view_of_column(str(c)) for c in view.cols])
    real = set(drop)
    eligible = varying & ~np.isin(view.cols, list(real))

    rng = np.random.default_rng(seed)
    draws: list[list[str]] = []
    for _ in range(n_draws):
        cols: list[str] = []
        if kind == "uniform":
            for block, n in per_block.items():
                cand = np.flatnonzero((labels == block) & eligible)
                cols += list(view.cols[rng.choice(cand, n, replace=False)])
        elif kind == "df_matched":
            taken: set[str] = set()
            for c in drop:
                block = view_of_column(c)
                target = df[int(np.flatnonzero(view.cols == c)[0])]
                cand = np.flatnonzero((labels == block) & eligible
                                      & ~np.isin(view.cols, list(taken)))
                near = cand[np.argsort(np.abs(df[cand] - target))[:n_neighbours]]
                pick = str(view.cols[rng.choice(near)])
                taken.add(pick)
                cols.append(pick)
        else:
            raise ValueError(f"unknown null kind {kind!r}; expected 'uniform' or 'df_matched'")
        draws.append(cols)
    return draws


def observed_medians() -> pd.DataFrame:
    """Frozen T2/P6.5 medians — read, never recomputed, so no extra test read happens."""
    frames = []
    if P65_M3.exists():
        p65 = pd.read_csv(P65_M3)
        p65 = p65[(p65["filter"] == FILTER) & (p65["model"].isin(MODELS))].assign(config="full")
        frames.append(p65[["config", "model", "mcc", "n_cols_kept"]])
    if T2_M3.exists():
        t2 = pd.read_csv(T2_M3)
        t2 = t2[(t2["filter"] == FILTER) & (t2["model"].isin(MODELS))]
        frames.append(t2[["config", "model", "mcc", "n_cols_kept"]])
    obs = pd.concat(frames, ignore_index=True)
    return obs.groupby(["config", "model"]).agg(
        observed_mcc=("mcc", "median"), n_cols=("n_cols_kept", "first")
    ).reset_index()


def summarize(draws_df: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for null_kind, sub in draws_df.groupby("null"):
        for model in MODELS:
            per_draw = sub[sub.model == model].groupby("draw")["mcc"].median()
            for _, o in obs[obs.model == model].iterrows():
                n_le = int((per_draw <= o.observed_mcc).sum())
                rows.append({
                    "null": null_kind, "model": model, "config": o.config,
                    "observed_mcc": round(o.observed_mcc, 4), "observed_n_cols": int(o.n_cols),
                    "n_draws": len(per_draw),
                    "null_median": round(float(per_draw.median()), 4),
                    "null_p05": round(float(per_draw.quantile(0.05)), 4),
                    "null_p95": round(float(per_draw.quantile(0.95)), 4),
                    "null_min": round(float(per_draw.min()), 4),
                    "null_max": round(float(per_draw.max()), 4),
                    "n_draws_le_observed": n_le,
                    "p_perm": round((1 + n_le) / (1 + len(per_draw)), 4),
                })
    return pd.DataFrame(rows).sort_values(["null", "model", "config"])


def run(n_draws: int, seeds: int, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    locked = load_locked()
    k = sum(locked[v]["k"] for v in ("header", "imported_dll", "function_call", "entropy"))
    view = ViewLoader().load(COMBINED_VIEW)

    rows = []
    t0 = time.perf_counter()
    for null_kind in NULLS:
        for i, cols in enumerate(random_drops(view, n_draws, DRAW_SEED, kind=null_kind)):
            for r in evaluate(drop_columns(view, cols), locked, k, seeds):
                rows.append({"null": null_kind, "draw": i, "dropped": "|".join(cols), **r})
            cur = pd.DataFrame(rows)
            med = cur[(cur.null == null_kind) & (cur.draw == i)]
            med = med.groupby("model")["mcc"].median().round(3).to_dict()
            logger.info("  [%s] draw %2d/%d  %5.1f min  median MCC=%s", null_kind, i + 1, n_draws,
                        (time.perf_counter() - t0) / 60, med)

    draws_df = pd.DataFrame(rows)
    summary = summarize(draws_df, observed_medians())
    out_dir.mkdir(parents=True, exist_ok=True)
    ResultsWriter.write_summary(draws_df, out_dir / "t10_ablation_null.csv")
    ResultsWriter.write_summary(summary, out_dir / "t10_ablation_null_summary.csv")
    return draws_df, summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-draws", type=int, default=N_DRAWS)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("results/p8"))
    p.add_argument("--dry-run", action="store_true", help="2 draws, 1 seed, separate output dir")
    a = p.parse_args(argv)

    n_draws, seeds = (2, 1) if a.dry_run else (a.n_draws, a.seeds)
    out_dir = (a.out_dir / "dryrun") if a.dry_run else a.out_dir
    _draws, summary = run(n_draws, seeds, out_dir)
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))

    if not a.dry_run:
        record(
            name="t10_ablation_null",
            purpose="Second-audit A1: pre-registered random-column-drop null for the T2 artifact "
                    "ablation. Drops 30 random columns with minus_BOTH's per-block counts, "
                    f"{n_draws} draws under each of two nulls (uniform, document-frequency-matched), "
                    f"combined4 + l1_lr + {{rf, lightgbm}} x {seeds} seeds, to test "
                    "whether the observed RF collapse is specific to the artifact columns or is "
                    "generic instability under feature-set perturbation.",
            config_used={"view": COMBINED_VIEW, "filter": FILTER, "models": list(MODELS),
                         "n_draws_per_null": n_draws, "nulls": list(NULLS), "seeds": seeds, "draw_seed": DRAW_SEED,
                         "prep_seed": PREP_SEED, "locked_params": load_locked()},
            outputs=[str(out_dir / "t10_ablation_null.csv"),
                     str(out_dir / "t10_ablation_null_summary.csv")],
            notes="Control only; no configuration is selected from this output. The observed T2/P6.5 "
                  "values are read from the frozen artifacts, not recomputed. N_DRAWS and the "
                  "decision rule were fixed before the run (see module docstring).",
        )


if __name__ == "__main__":
    main()
