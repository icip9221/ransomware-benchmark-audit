"""T17 — the import-less shortcut, measured rather than asserted (Phase 13; work package 3).

Section 5.4 reports that four of five models reach 100% recall on the 48 held-out
ransomware samples whose import tables are empty, and T4 showed the behaviour
survives removing the 52 all-zero training rows. What neither established is the
other half of the ledger: **what does that rule cost in precision, and is the
benchmark even able to charge it?**

The answer to the second question determines the first, and it is structural:

    test goodware with no import table = 0

There is no counterexample in the held-out set. A rule "no import table implies
ransomware" is therefore correct on 48 of 48 applicable test samples *by
construction of the split*, not because the model learned something sound. On the
training side the same rule would be right 48 times and wrong 4 (precision 0.923)
— enough for a model to learn it, and nothing downstream can contradict it. That
is not a model exploiting a shortcut so much as a benchmark unable to detect one,
which is this paper's thesis in miniature.

Everything here is a **pure re-read** of `results/m3_predictions.csv` plus the
feature views used to identify empty rows and to build matched controls. Nothing
is fitted, the test set is not re-scored, and no post-hoc manifest entry is added.

Matched controls: each of the 48 import-less samples is paired with the
non-empty held-out ransomware closest to it in file size, total entropy and
section count (standardised Euclidean distance), so the score comparison is not
confounded by the packing that produced the empty import table in the first place.

With `--ablation` the script additionally refits three of T16's configurations --
nothing removed, the 30 pre-registered artifact columns, and every import-derived
column -- storing per-sample predictions this time, to settle which reading of the
shortcut is right. If the 48 are still caught when no import feature survives, the
rule the models learned was never about imports.

Outputs: results/p13/t17_contingency.csv    (the 2x2 the plan asks for)
         results/p13/t17_recall_by_config.csv
         results/p13/t17_scores.csv         (empty vs matched vs unmatched)
         results/p13/t17_summary.csv
         results/p13/t17_ablation_recall.csv  (--ablation only)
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

from effdim.load import ViewLoader

logger = logging.getLogger(__name__)


def dense(X):
    return np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)


def empty_import_mask(loader: ViewLoader):
    v = loader.load("imported_dll")
    return v, dense(v.X_tr).sum(1) == 0, dense(v.X_te).sum(1) == 0


def contingency(v, e_tr, e_te) -> pd.DataFrame:
    rows = []
    for split, y, e in (("train", v.y_tr, e_tr), ("test", v.y_te, e_te)):
        for cls, lab in ((1, "ransomware"), (0, "goodware")):
            m = y == cls
            rows.append({"split": split, "class": lab,
                         "has_imports": int((m & ~e).sum()),
                         "no_imports": int((m & e).sum())})
    return pd.DataFrame(rows)


def covariates(loader: ViewLoader) -> pd.DataFrame:
    """Size, section count and total entropy per held-out sample, for matching."""
    h = loader.load("header")
    cols = list(h.cols)
    Xh = dense(h.X_te)
    out = {"id": np.asarray(h.ids_te)}
    for want, name in (("SizeOfImage", "size"), ("NumberOfSections", "n_sections")):
        if want in cols:
            out[name] = Xh[:, cols.index(want)]
    e = loader.load("entropy")
    ec = list(e.cols)
    if "Total" in ec:
        out["entropy"] = dense(e.X_te)[:, ec.index("Total")]
    return pd.DataFrame(out)


def match_controls(cov: pd.DataFrame, empty_ids: set, rw_ids: set) -> pd.DataFrame:
    """Nearest non-empty ransomware for each empty one, on standardised covariates."""
    feats = [c for c in ("size", "n_sections", "entropy") if c in cov.columns]
    d = cov[cov.id.isin(rw_ids)].copy()
    Z = d[feats].to_numpy(float)
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) == 0, 1, Z.std(0))
    d = d.assign(**{f"z{i}": Z[:, i] for i in range(Z.shape[1])})
    zc = [f"z{i}" for i in range(Z.shape[1])]
    emp = d[d.id.isin(empty_ids)]
    pool = d[~d.id.isin(empty_ids)]
    rows = []
    for r in emp.itertuples():
        dist = np.linalg.norm(pool[zc].to_numpy() - np.array([getattr(r, c) for c in zc]), axis=1)
        j = int(np.argmin(dist))
        rows.append({"empty_id": int(r.id), "matched_id": int(pool.iloc[j].id),
                     "distance": float(dist[j])})
    return pd.DataFrame(rows)


def ablation_recall(loader: ViewLoader, empty_ids: set, matched_ids: set, seeds: int) -> pd.DataFrame:
    """Refit three T16 configurations, keeping per-sample predictions.

    The question T16 could not answer: are the 48 import-less samples still caught
    when every import-derived column is gone? If they are, the rule was never about
    the import table.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split
    from effdim.load import COMBINED_SEP, COMBINED_VIEW, combined_blocks
    from effdim.models import cast_for_model, make_model
    from effdim.posthoc import load_locked
    from experiments.pipeline_lofo_m1 import PREP_SEED
    from experiments.rq4_combined_view import build_prep
    from experiments.rq4_combined_artifact_ablation import drop_columns, exclusion_groups

    locked = load_locked()
    k = sum(locked[v]["k"] for v in ("header", "imported_dll", "function_call", "entropy"))
    view = ViewLoader().load(COMBINED_VIEW)
    groups = exclusion_groups()
    imports = [c for c in view.cols
               if c.split(COMBINED_SEP)[0] in ("imported_dll", "function_call")]
    CFG = {"A0_none": [], "A1_artifact30": groups["minus_BOTH"], "A5_imports": imports}

    rows = []
    for name, drop in CFG.items():
        v = drop_columns(view, drop) if drop else view
        fit_idx, _ = train_test_split(np.arange(len(v.y_tr)), test_size=0.15,
                                      random_state=PREP_SEED, stratify=v.y_tr)
        prep = build_prep("l1_lr", combined_blocks(v.cols), locked, k)
        prep.fit(v.X_tr[fit_idx], v.y_tr[fit_idx])
        X_fit, X_te = prep.transform(v.X_tr[fit_idx]), prep.transform(v.X_te)
        ids = np.asarray(v.ids_te)
        rw = v.y_te == 1
        grp = np.where(np.isin(ids, list(empty_ids)), "empty",
                       np.where(np.isin(ids, list(matched_ids)), "matched", "other_rw"))
        for model in ("rf", "logreg", "knn"):
            for seed in range(seeds):
                clf = make_model(model, seed=seed)
                clf.fit(cast_for_model(X_fit, model), v.y_tr[fit_idx])
                yp = clf.predict(cast_for_model(X_te, model))
                for g in ("empty", "matched", "other_rw"):
                    m = rw & (grp == g)
                    if m.sum():
                        rows.append({"config": name, "n_dropped": len(drop), "model": model,
                                     "seed": seed, "group": g, "n": int(m.sum()),
                                     "recall": float(yp[m].mean())})
    d = pd.DataFrame(rows)
    return (d.groupby(["config", "n_dropped", "model", "group"])
            .recall.median().unstack("group").reset_index())


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p13"))
    p.add_argument("--ablation", action="store_true",
                   help="refit A0/A1/A5 storing per-sample predictions (~2 min, registered)")
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loader = ViewLoader()
    v, e_tr, e_te = empty_import_mask(loader)
    cont = contingency(v, e_tr, e_te)
    cont.to_csv(args.out_dir / "t17_contingency.csv", index=False)
    logger.info("contingency:\n%s", cont.to_string(index=False))

    empty_ids = set(np.asarray(v.ids_te)[e_te].tolist())
    rw_ids = set(np.asarray(v.ids_te)[v.y_te == 1].tolist())
    gw_no_imports = int(((v.y_te == 0) & e_te).sum())

    pred = pd.read_csv(args.predictions)
    pred["is_empty"] = pred.id.isin(empty_ids)

    rw = pred[pred.y_true == 1]
    rec = (rw.groupby(["view", "filter", "model", "is_empty"])
           .y_pred.mean().unstack("is_empty").reset_index())
    rec.columns = [*rec.columns[:3], "recall_nonempty", "recall_empty"]
    rec["delta"] = rec.recall_empty - rec.recall_nonempty
    rec.to_csv(args.out_dir / "t17_recall_by_config.csv", index=False)

    cov = covariates(loader)
    pairs = match_controls(cov, empty_ids, rw_ids)
    matched_ids = set(pairs.matched_id)
    logger.info("matched %d controls, median covariate distance %.3f",
                len(pairs), pairs.distance.median())

    def grp(r):
        return "empty" if r.id in empty_ids else ("matched" if r.id in matched_ids else "other_rw")
    s = rw.copy()
    s["group"] = [grp(r) for r in s.itertuples()]
    sc = (s.groupby(["view", "model", "group"])
          .agg(n=("id", "nunique"), recall=("y_pred", "mean"), mean_score=("score", "mean"))
          .reset_index())
    sc.to_csv(args.out_dir / "t17_scores.csv", index=False)

    g = sc.groupby("group").agg(recall=("recall", "median"), mean_score=("mean_score", "median"))

    # The gap must be paired by configuration, not taken between three independently
    # computed medians. Each (view, model) cell scores all three groups, so the cell is
    # the unit; differencing group medians is the same median-of-X versus X-of-medians
    # defect this paper removes from Section 5.3 (Appendix C.3). The unpaired form is
    # kept alongside for traceability, as the pooling gap is.
    w = sc.pivot_table(index=["view", "model"], columns="group", values="recall")
    paired_unmatched = float((w["empty"] - w["other_rw"]).median())
    paired_matched = float((w["empty"] - w["matched"]).median())
    explained = (paired_unmatched - paired_matched) / paired_unmatched

    summary = pd.DataFrame([
        {"quantity": "Held-out goodware with no import table", "value": float(gw_no_imports)},
        {"quantity": "Held-out ransomware with no import table", "value": float(len(empty_ids))},
        {"quantity": "Training ransomware with no import table",
         "value": float(((v.y_tr == 1) & e_tr).sum())},
        {"quantity": "Training goodware with no import table",
         "value": float(((v.y_tr == 0) & e_tr).sum())},
        {"quantity": "Precision of 'no imports => ransomware' on TRAIN",
         "value": float(((v.y_tr == 1) & e_tr).sum()) / float(e_tr.sum())},
        {"quantity": "Precision of the same rule on TEST (no counterexample exists)",
         "value": 1.0},
        {"quantity": "Median recall over configs, import-less samples",
         "value": float(g.loc["empty", "recall"]) if "empty" in g.index else np.nan},
        {"quantity": "Median recall over configs, covariate-matched ransomware",
         "value": float(g.loc["matched", "recall"]) if "matched" in g.index else np.nan},
        {"quantity": "Median recall over configs, remaining ransomware",
         "value": float(g.loc["other_rw", "recall"]) if "other_rw" in g.index else np.nan},
        {"quantity": "Configs (of 160) with recall 1.0 on the import-less samples",
         "value": float((rec.recall_empty >= 1.0).sum())},
        {"quantity": "Paired recall gap, import-less minus remaining ransomware "
                     "(median over the 20 view x model cells)",
         "value": paired_unmatched},
        {"quantity": "Paired recall gap, import-less minus covariate-matched ransomware",
         "value": paired_matched},
        {"quantity": "Share of the gap explained by size, entropy and section structure",
         "value": float(explained)},
        {"quantity": "Unpaired gap vs remaining (difference of medians) — superseded, "
                     "kept for traceability",
         "value": float(g.loc["empty", "recall"] - g.loc["other_rw", "recall"])},
        {"quantity": "Unpaired gap vs matched (difference of medians) — superseded",
         "value": float(g.loc["empty", "recall"] - g.loc["matched", "recall"])},
        {"quantity": "Distinct matched controls backing the 48 pairs",
         "value": float(pairs.matched_id.nunique())},
        {"quantity": "Times the most-reused matched control is used",
         "value": float(pairs.matched_id.value_counts().iloc[0])},
    ])
    summary.to_csv(args.out_dir / "t17_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    if args.ablation:
        # The default path above only re-reads frozen predictions; this branch refits
        # and re-scores the held-out set, so it -- and only it -- registers.
        from effdim.posthoc import load_locked, record
        print()
        abl = ablation_recall(loader, empty_ids, matched_ids, args.seeds)
        abl.to_csv(args.out_dir / "t17_ablation_recall.csv", index=False)
        print(abl.round(4).to_string(index=False))
        record(
            name="t17_import_shortcut",
            purpose="Phase 13 / work package 3, --ablation mode: refit three of T16's configurations "
                    "(nothing removed; the 30 artifact columns; every import-derived column) x "
                    f"{{rf, logreg, knn}} x {args.seeds} seeds, storing per-sample predictions, to test "
                    "whether the 48 import-less held-out samples are still caught when no import "
                    "feature survives.",
            config_used={"view": "combined4", "filter": "l1_lr",
                         "models": ["rf", "logreg", "knn"], "seeds": args.seeds,
                         "configs": ["A0_none", "A1_artifact30", "A5_imports"],
                         "locked_params": load_locked()},
            outputs=[str(args.out_dir / "t17_ablation_recall.csv")],
            notes="The default (non---ablation) path fits nothing and is a re-read, not a refit.",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
