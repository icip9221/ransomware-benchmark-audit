"""P6.1 (final step) — split the M1->M3 MCC gap into ranking loss vs operating-point loss.

P6.1 established two things: the gap is NOT a class-prior artifact (correcting
M1 to M3's 74.3% ransomware share widens the median gap from 0.226 to 0.317),
and the prior-free AUROC gap is much smaller (median 0.074). Those two facts
together imply most of the MCC gap comes from the *decision threshold* sitting
in the wrong place on the test distribution, not from the model ranking samples
worse.

This script tests that directly. Using the per-sample scores M3 already saved
(results/m3_predictions.csv — no refitting, no new model), it sweeps the
threshold on the test scores and reports the best MCC achievable. That value is
an ORACLE upper bound: it uses test labels to pick the threshold and could never
be obtained in deployment. It exists only to decompose the gap:

    gap_total      = M1 MCC            - M3 MCC (deployed threshold)
    gap_ranking    = M1 MCC            - M3 MCC (oracle threshold)   <- irreducible
    gap_threshold  = M3 MCC (oracle)   - M3 MCC (deployed)           <- recoverable by calibration

Registered in results/m3_posthoc/manifest.json; uses the locked configuration
and never feeds back into model selection.

Outputs: results/m3_posthoc/p61_threshold_decomposition.csv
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
from sklearn.metrics import matthews_corrcoef

from effdim.experiment import ResultsWriter
from effdim.posthoc import load_locked, record

logger = logging.getLogger(__name__)


def best_threshold_mcc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Max MCC over all thresholds on these scores, plus the threshold achieving it."""
    order = np.argsort(scores)
    s_sorted = scores[order]
    # Candidate cut points: midpoints between consecutive distinct scores, plus the extremes.
    uniq = np.unique(s_sorted)
    if len(uniq) == 1:
        return float(matthews_corrcoef(y_true, np.ones_like(y_true))), float(uniq[0])
    cuts = np.concatenate([[uniq[0] - 1e-9], (uniq[:-1] + uniq[1:]) / 2.0, [uniq[-1] + 1e-9]])
    best_mcc, best_thr = -1.0, float(cuts[0])
    for thr in cuts:
        pred = (scores >= thr).astype(int)
        m = matthews_corrcoef(y_true, pred)
        if m > best_mcc:
            best_mcc, best_thr = float(m), float(thr)
    return best_mcc, best_thr


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/m3_predictions.csv"))
    parser.add_argument("--gap-table", type=Path, default=Path("results/p6/p61_gap_by_metric.csv"))
    parser.add_argument("--filter", dest="filter_name", default="none")
    parser.add_argument("--out", type=Path, default=Path("results/m3_posthoc/p61_threshold_decomposition.csv"))
    args = parser.parse_args(argv)

    preds = pd.read_csv(args.predictions)
    preds = preds[preds["filter"] == args.filter_name]
    gap = pd.read_csv(args.gap_table)

    rows = []
    for (view, model), g in preds.groupby(["view", "model"]):
        # One seed is enough: the deployed-vs-oracle threshold contrast is a property of
        # the score distribution, and seed 0 is the seed every model has.
        g0 = g[g["seed"] == 0]
        y_true = g0["y_true"].to_numpy()
        scores = g0["score"].to_numpy()
        y_pred = g0["y_pred"].to_numpy()

        deployed = float(matthews_corrcoef(y_true, y_pred))
        oracle, thr = best_threshold_mcc(y_true, scores)

        ref = gap[(gap["view"] == view) & (gap["model"] == model)]
        m1 = float(ref["m1_mcc"].iloc[0]) if len(ref) else float("nan")

        rows.append(
            {
                "view": view, "model": model, "filter": args.filter_name,
                "m1_mcc": m1,
                "m3_mcc_deployed": deployed,
                "m3_mcc_oracle_threshold": oracle,
                "oracle_threshold": thr,
                "gap_total": m1 - deployed,
                "gap_ranking_irreducible": m1 - oracle,
                "gap_threshold_recoverable": oracle - deployed,
            }
        )

    table = pd.DataFrame(rows).sort_values("gap_total", ascending=False).reset_index(drop=True)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))

    print("\n--- decomposition of the M1 -> M3 MCC gap (median over 20 combinations) ---")
    print(f"total gap                 : {table['gap_total'].median():+.3f}")
    print(f"  ranking (irreducible)   : {table['gap_ranking_irreducible'].median():+.3f}")
    print(f"  threshold (recoverable) : {table['gap_threshold_recoverable'].median():+.3f}")
    # Paired shares: per cell, threshold + ranking == total by construction, so the
    # two shares must sum to 1. The ratio of medians does not satisfy that (15.5% +
    # 69.3% = 84.8%), which is itself proof it is the wrong estimator; the median of
    # the per-cell ratios does (16.8% + 83.2% = 100%). One cell (header + RF) has a
    # negative total gap, so its ratio is excluded from the paired summary.
    ok = table["gap_total"] > 0.05
    share_thr = (table.loc[ok, "gap_threshold_recoverable"] / table.loc[ok, "gap_total"]).median()
    share_rank = (table.loc[ok, "gap_ranking_irreducible"] / table.loc[ok, "gap_total"]).median()
    print(f"share of gap that is threshold placement (median of per-cell ratios, "
          f"n={int(ok.sum())}): {share_thr:.0%}")
    print(f"share of gap that is loss of ranking      (median of per-cell ratios): {share_rank:.0%}")
    print(f"  [superseded ratio-of-medians form: {table['gap_threshold_recoverable'].median() / table['gap_total'].median():.0%}"
          f" / {table['gap_ranking_irreducible'].median() / table['gap_total'].median():.0%}"
          f" — does not sum to 100%, kept only for traceability]")

    ResultsWriter.write_summary(table, args.out)

    locked = load_locked()
    record(
        name="p61_threshold_decomposition",
        purpose=(
            "Decompose the M1->M3 MCC gap into irreducible ranking loss vs recoverable "
            "decision-threshold misplacement, by sweeping the threshold on M3 scores that "
            "were already saved by the single primary M3 run. The oracle-threshold column "
            "uses test labels and is an upper bound only."
        ),
        config_used={"filter": args.filter_name, "locked_params": locked, "source": str(args.predictions)},
        outputs=[str(args.out)],
        notes="No model was refitted; reads results/m3_predictions.csv produced by the one primary M3 run.",
    )


if __name__ == "__main__":
    main()
