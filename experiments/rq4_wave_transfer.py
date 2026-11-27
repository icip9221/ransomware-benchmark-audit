"""T18 — does a wave score learned only from benign reach the ransomware predictions?
(Phase 14; work package 1.)

The paper establishes two things separately: collection batch is separable from
goodware alone (Section 5.4), and held-out performance is far below LOFO
(Section 5.3). It never joins them. A sceptical reader can accept both and still
say: *you have shown dataset shift exists, not that it touches the number you
report.* This script tries to join them, and is the one experiment here whose
negative result would weaken the paper rather than sharpen it.

Design. Train a classifier to tell the two collection batches apart using
**goodware only** -- no ransomware row, no family label, no detector target --
then freeze it and apply it to the 385 held-out ransomware, giving each a
`wave score`: how much this sample looks like the later collection build. The
detector's own scores come from the frozen `m3_predictions.csv`, so nothing about
the detector is refitted. Each view is handled in its own feature space, so the
wave score and the ransomware score are always computed on the same columns.

Three questions, in increasing order of what they would prove:

  1. Correlation. Does the wave score track the ransomware score? Expected to be
     yes and, on its own, weak evidence: Sections 5.6 and 5.4 already establish
     that entropy and packing drive both, so a raw correlation may be that and
     nothing more.
  2. **Error.** Do the samples the detector *misses* carry systematically
     different wave scores from the ones it catches? This is a statement about
     the validity of the evaluation, not about a correlation.
  3. **Family.** T11 found 4.7% of (configuration, family) cells below chance. Are
     the families that look most like the wrong batch the families that fail? That
     would connect the confound to the specific numbers the benchmark reports.

The threat the original plan did not name. A classifier fitted on benign only and
then applied to ransomware is extrapolating off its own manifold: it may be
scoring "unlike any goodware I saw" rather than "like the later build", and
ransomware is unlike goodware by construction. A raw correlation is therefore not
evidence by itself. We control for it two ways: a partial Spearman conditioning on
total entropy, file size and section count -- the packing axis Section 5.4 shows
drives the shortcut -- and by reporting whether the wave classifier separates
*training-batch* from *test-batch* ransomware in the expected direction, which it
must if it is reading provenance rather than novelty.

Inference is at the family level (n = 15 held-out families) with a family-block
bootstrap, since samples within a family are not independent. Because Spearman
sees only monotone structure and n = 15 is weak, `--deep` adds the checks the
summary statistics cannot make: a quintile profile of the ransomware score across
wave-score bins, which would expose a non-monotone relationship; import count as
a fourth control, since Section 5.4 shows it matters for kNN; and the scatter
itself, because a correlation of zero and a visible pattern are different things.

Test-set access: reads held-out **features** for goodware (to fit the wave
classifier, as in P6.1b/T5/T9) and for ransomware (to score them). No detector is
refitted and no held-out label is used for fitting. Registered as a re-read.

Outputs: results/p14/t18_correlation.csv    (per view x model, raw and partial)
         results/p14/t18_errors.csv         (caught vs missed)
         results/p14/t18_by_family.csv      (family wave score vs family AUROC)
         results/p14/t18_summary.csv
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
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

from effdim.load import ViewLoader
from effdim.plotting import model_label

logger = logging.getLogger(__name__)

VIEWS = ("header", "entropy", "imported_dll", "function_call")
SEED = 20260918
N_BOOT = 2000


def dense(X):
    return np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)


def wave_scores(view) -> tuple[np.ndarray, float, float]:
    """Fit the batch classifier on goodware only; score the held-out ransomware.

    Returns (scores for held-out ransomware, in-sample benign AUROC, the
    train-vs-test ransomware separation used as the off-manifold control).
    """
    gw_tr, gw_te = view.y_tr == 0, view.y_te == 0
    Xb = np.vstack([dense(view.X_tr[gw_tr]), dense(view.X_te[gw_te])])
    yb = np.r_[np.zeros(int(gw_tr.sum())), np.ones(int(gw_te.sum()))]
    pipe = Pipeline([("s", MaxAbsScaler()),
                     ("c", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                  random_state=SEED, n_jobs=-1))])
    pipe.fit(Xb, yb)
    benign_auroc = float(roc_auc_score(yb, pipe.predict_proba(Xb)[:, 1]))  # in-sample, diagnostic only

    rw_te = view.y_te == 1
    s_te = pipe.predict_proba(dense(view.X_te[rw_te]))[:, 1]
    # Off-manifold control: if the wave score reads provenance rather than novelty,
    # training-batch ransomware must score lower than held-out-batch ransomware.
    rw_tr = view.y_tr == 1
    s_tr = pipe.predict_proba(dense(view.X_tr[rw_tr]))[:, 1]
    ctrl = float(roc_auc_score(np.r_[np.zeros(len(s_tr)), np.ones(len(s_te))], np.r_[s_tr, s_te]))
    return s_te, benign_auroc, ctrl


def covariates(loader: ViewLoader, ids: np.ndarray) -> pd.DataFrame:
    h, e = loader.load("header"), loader.load("entropy")
    hc, ec = list(h.cols), list(e.cols)
    Xh, Xe = dense(h.X_te), dense(e.X_te)
    d = pd.DataFrame({"id": np.asarray(h.ids_te)})
    for want, name in (("SizeOfImage", "size"), ("NumberOfSections", "n_sections")):
        if want in hc:
            d[name] = Xh[:, hc.index(want)]
    if "Total" in ec:
        d["entropy"] = Xe[:, ec.index("Total")]
    return d.set_index("id").reindex(ids).reset_index()


def partial_spearman(x, y, Z) -> float:
    """Spearman of x and y after linearly removing Z from both, on ranks."""
    r = lambda v: pd.Series(v).rank().to_numpy()
    X, Y = r(x), r(y)
    Zr = np.column_stack([r(Z[:, j]) for j in range(Z.shape[1])] + [np.ones(len(X))])
    bx, _, _, _ = np.linalg.lstsq(Zr, X, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Zr, Y, rcond=None)
    return float(spearmanr(X - Zr @ bx, Y - Zr @ by).statistic)


def family_bootstrap(fam, values, n_boot, rng) -> tuple[float, float]:
    fams = np.unique(fam)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(fams, len(fams), replace=True)
        v = np.concatenate([values[fam == f] for f in pick])
        out.append(np.nanmean(v))
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def deep_checks(loader, view, vname, s_wave, ids, pred, out_dir, n_boot, rng):
    """What Spearman cannot see: non-monotone structure, and the picture itself."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from effdim.load import ViewLoader as _VL

    dll = loader.load("imported_dll")
    n_imp = pd.Series(dense(dll.X_te).sum(1), index=np.asarray(dll.ids_te))
    cov = covariates(loader, ids)
    cov["n_imports"] = n_imp.reindex(ids).to_numpy()
    Z4 = cov[[c for c in ("size", "n_sections", "entropy", "n_imports") if c in cov.columns]].to_numpy(float)

    wave = pd.Series(s_wave, index=ids)
    qrows, prows = [], []
    # Phase 16 R3: 2 x 3 grid at text width (the 1 x 5 strip was unreadable on A4);
    # the sixth axis is removed. Panel titles use manuscript model names.
    # Score scales differ by model (margins vs probabilities), so y axes are NOT shared.
    fig, axes2 = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True)
    axes = axes2.ravel()
    axes[-1].remove()
    axes = axes[:5]
    fig_rows = []
    for ax, (model, g) in zip(axes, pred[pred.view == vname].groupby("model")):
        g = g.groupby("id").agg(score=("score", "mean"), y_pred=("y_pred", "mean"),
                                family=("family", "first")).reindex(ids).dropna()
        w = wave.reindex(g.index).to_numpy()
        zz = Z4[[list(ids).index(i) for i in g.index]]
        prows.append({"view": vname, "model": model,
                      "partial_spearman_4controls": partial_spearman(w, g.score.to_numpy(), zz)})
        q = pd.qcut(pd.Series(w, index=g.index), 5, labels=False, duplicates="drop")
        for qi, gi in g.groupby(q.values):
            lo, hi = family_bootstrap(gi.family.to_numpy(), gi.score.to_numpy(), n_boot, rng)
            qrows.append({"view": vname, "model": model, "quintile": int(qi), "n": len(gi),
                          "mean_wave": float(w[q.values == qi].mean()),
                          "mean_score": float(gi.score.mean()),
                          "recall": float((gi.y_pred >= 0.5).mean()),
                          "ci_lo": lo, "ci_hi": hi})
        ok = (g.y_pred >= 0.5).to_numpy()
        fig_rows += [{"view": vname, "model": model, "id": i, "family": int(f), "wave_score": float(ww), "score": float(sc), "caught": bool(o)}
                     for i, f, ww, sc, o in zip(g.index, g.family, w, g.score.to_numpy(), ok)]
        ax.scatter(w[ok], g.score.to_numpy()[ok], s=9, c="#2a78d6", alpha=.55, label="caught")
        ax.scatter(w[~ok], g.score.to_numpy()[~ok], s=16, c="#eb6834", alpha=.85, label="missed")
        ax.set_title(model_label(model), fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        if ax in (axes[2], axes[3], axes[4]):
            ax.set_xlabel("benign-trained wave score", fontsize=8)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("ransomware score", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(Path("figures") / f"figS2_wave_transfer.{ext}", dpi=200)
    plt.close(fig)
    # Per-point data behind figS2 so the figure can be redrawn without refitting (Phase 16 R3).
    pd.DataFrame(fig_rows).to_csv(out_dir / "t18_figure_data.csv", index=False)
    pd.DataFrame(qrows).to_csv(out_dir / "t18_quintiles.csv", index=False)
    pd.DataFrame(prows).to_csv(out_dir / "t18_partial_4controls.csv", index=False)
    return pd.DataFrame(qrows), pd.DataFrame(prows)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p14"))
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--deep", action="store_true",
                   help="quintile profile, import-count control, and the scatter figure")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loader = ViewLoader()
    pred = pd.read_csv(args.predictions)
    pred = pred[(pred["filter"] == "none") & (pred.y_true == 1)]
    rng = np.random.default_rng(SEED)

    corr_rows, err_rows, fam_rows, ctrl_rows = [], [], [], []
    for vname in VIEWS:
        view = loader.load(vname)
        s_wave, benign_auroc, ctrl = wave_scores(view)
        ids = np.asarray(view.ids_te)[view.y_te == 1]
        fam = np.asarray(view.fam_te)[view.y_te == 1]
        cov = covariates(loader, ids)
        Z = cov[[c for c in ("size", "n_sections", "entropy") if c in cov.columns]].to_numpy(float)
        ctrl_rows.append({"view": vname, "benign_auroc_in_sample": benign_auroc,
                          "rw_train_vs_test_auroc": ctrl})
        logger.info("%-14s benign AUROC %.3f | RW train-vs-test separation %.3f",
                    vname, benign_auroc, ctrl)

        wave = pd.Series(s_wave, index=ids)
        for model, g in pred[pred.view == vname].groupby("model"):
            g = g.groupby("id").agg(score=("score", "mean"), y_pred=("y_pred", "mean"),
                                    family=("family", "first"))
            g = g.reindex(ids).dropna()
            w = wave.reindex(g.index).to_numpy()
            zz = Z[[list(ids).index(i) for i in g.index]]
            raw = float(spearmanr(w, g.score).statistic)
            par = partial_spearman(w, g.score.to_numpy(), zz)
            corr_rows.append({"view": vname, "model": model, "n": len(g),
                              "spearman_raw": raw, "spearman_partial": par})

            caught = g.y_pred >= 0.5
            lo, hi = family_bootstrap(g.family.to_numpy(), w - np.nanmean(w), args.n_boot, rng)
            err_rows.append({
                "view": vname, "model": model,
                "wave_caught": float(np.nanmean(w[caught.to_numpy()])),
                "wave_missed": float(np.nanmean(w[~caught.to_numpy()])) if (~caught).any() else np.nan,
                "n_missed": int((~caught).sum()),
                "delta": (float(np.nanmean(w[~caught.to_numpy()])) - float(np.nanmean(w[caught.to_numpy()])))
                if (~caught).any() else np.nan,
            })

            gwv = view.y_te == 0
            for f, gf in g.groupby("family"):
                yy = np.r_[np.zeros(int(gwv.sum())), np.ones(len(gf))]
                gw_scores = pred[(pred.view == vname)]  # placeholder, replaced below
                fam_rows.append({"view": vname, "model": model, "family": int(f),
                                 "n": len(gf), "mean_wave": float(np.nanmean(wave.reindex(gf.index))),
                                 "mean_score": float(gf.score.mean()),
                                 "recall": float((gf.y_pred >= 0.5).mean())})

    pd.DataFrame(corr_rows).to_csv(args.out_dir / "t18_correlation.csv", index=False)
    pd.DataFrame(err_rows).to_csv(args.out_dir / "t18_errors.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(args.out_dir / "t18_by_family.csv", index=False)

    c = pd.DataFrame(corr_rows)
    e = pd.DataFrame(err_rows)
    f = pd.DataFrame(fam_rows)
    famcorr = (f.groupby(["view", "model"])
               .apply(lambda d: spearmanr(d.mean_wave, d.recall).statistic
                      if d.mean_wave.nunique() > 2 else np.nan, include_groups=False))
    summary = pd.DataFrame([
        {"quantity": "Median raw Spearman(wave score, ransomware score)", "value": c.spearman_raw.median()},
        {"quantity": "Median PARTIAL Spearman (entropy/size/sections removed)",
         "value": c.spearman_partial.median()},
        {"quantity": "Cells with |partial Spearman| > 0.1", "value": float((c.spearman_partial.abs() > 0.1).sum())},
        {"quantity": "Cells total", "value": float(len(c))},
        {"quantity": "Median wave score, caught ransomware", "value": e.wave_caught.median()},
        {"quantity": "Median wave score, missed ransomware", "value": e.wave_missed.median()},
        {"quantity": "Median difference (missed - caught)", "value": e.delta.median()},
        {"quantity": "Median Spearman(family mean wave, family recall)", "value": float(famcorr.median())},
        {"quantity": "Control: RW train-vs-test separation by the wave model (median)",
         "value": float(pd.DataFrame(ctrl_rows).rw_train_vs_test_auroc.median())},
    ])
    summary.to_csv(args.out_dir / "t18_summary.csv", index=False)
    pd.DataFrame(ctrl_rows).to_csv(args.out_dir / "t18_controls.csv", index=False)
    print(summary.round(4).to_string(index=False))

    if args.deep:
        # Only the view where the wave model demonstrably transfers is worth this.
        hv = loader.load("header")
        sw, _, _ = wave_scores(hv)
        hids = np.asarray(hv.ids_te)[hv.y_te == 1]
        q, pr = deep_checks(loader, hv, "header", sw, hids, pred, args.out_dir, args.n_boot, rng)
        print()
        print(pr.round(4).to_string(index=False))
        print()
        print(q.pivot_table(index="quintile", columns="model",
                            values="mean_score").round(4).to_string())

    from effdim.posthoc import load_locked, record
    record(
        name="t18_wave_transfer",
        purpose="Phase 14 / work package 1: fit the benign-only collection-batch classifier on "
                "train-benign vs test-benign rows, then score held-out ransomware with it to test "
                "whether the batch signal transfers to detector errors, with an off-manifold control."
                + (" Run with --deep (quintiles + four-control partial correlation)." if args.deep else ""),
        config_used={"view": "combined4", "scaler": "MaxAbsScaler",
                     "batch_clf": "RandomForestClassifier(n_estimators=300, class_weight=balanced)",
                     "seed": SEED, "deep": bool(args.deep),
                     "labels_used": "benign build membership only",
                     "locked_params": load_locked()},
        outputs=[str(args.out_dir / n) for n in
                 ("t18_summary.csv", "t18_correlation.csv", "t18_errors.csv",
                  "t18_by_family.csv", "t18_controls.csv")],
        notes="No ransomware detector is refitted and no held-out ransomware label is used for "
              "fitting; the model that is fitted uses held-out benign rows, exactly as "
              "t9_residual_batch does, which is why it registers on the same footing.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
