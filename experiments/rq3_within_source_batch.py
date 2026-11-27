"""T36 — benign-only batch test within one benign source (second review, Major 4).

Why
---
The second review (Major 4) asks whether the
benign batch AUROC of 0.92-0.96 (Table 6) only reflects a different mix of benign sources in
the two partitions. T35(C) classifies the benign files by name: training 32 installers /
135 PortableApps packages / 967 other (Windows system binaries and no-install tools), test
56 / 41 / 36. The two partitions are composed very differently, so the pooled test cannot
separate "different sources" from "different collection build". Testing train-batch against
test-batch benign files WITHIN one source removes the composition difference.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Sources: T35's file-name heuristic (results/p18/t35_benign_sources.csv): "portableapps"
(name ends in .paf.exe), "installer" (name contains setup/install), "other".
For each source and each of the four structural views: benign rows of that source only,
batch label 0 = training partition, 1 = test partition; effdim.audit.benign_batch_separability
with the Table 6 estimators (random forest 300 trees balanced and max-abs + L2 logistic
regression, 5-fold stratified CV, seed 0) and 200 label permutations (same random stream).
Sizes (train / test): portableapps 135 / 41, installer 32 / 56, other 967 / 36.
Reading rule, per source, random forest:
  AUROC >= 0.80 and p <= 0.05 -> batch structure beyond source composition in that source;
  AUROC <= 0.60 or p > 0.05  -> no evidence of batch structure within that source;
  in between                 -> weak; reported as such.
The "other" stratum mixes Windows system binaries and no-install tools, so it is not a clean
single source; PortableApps is the cleanest stratum (one distributor, one packaging format).
Prediction written down before running: PortableApps and "other" stay above 0.80 (the
collection build is visible within a source); installer is uncertain with 32 training files.

This fits batch classifiers on benign test rows -> registered post-hoc analysis
(t36_within_source_batch). No ransomware row, no family label, no detector.

Outputs (results/p18/): t36_within_source_batch.csv
Run: .env/bin/python experiments/rq3_within_source_batch.py --n-perm 200 --n-jobs 10
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging

import numpy as np
import pandas as pd
from scipy import sparse

from effdim import audit
from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.posthoc import record

OUT = Path("results/p18")
VIEWS = ["header", "entropy", "imported_dll", "function_call"]
SOURCES = ["portableapps", "installer", "other"]


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=10)
    a = p.parse_args(argv)
    src = pd.read_csv(OUT / "t35_benign_sources.csv").set_index("ID").source_heuristic
    rows = []
    for v in VIEWS:
        view = ViewLoader().load(v)
        gw, gwt = view.y_tr == 0, view.y_te == 0
        ids = np.r_[view.ids_tr[gw], view.ids_te[gwt]]
        if sparse.issparse(view.X_tr):
            X = sparse.vstack([sparse.csr_matrix(view.X_tr[gw]), sparse.csr_matrix(view.X_te[gwt])]).tocsr()
        else:
            X = np.vstack([view.X_tr[gw], view.X_te[gwt]])
        b = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        s = src.reindex(ids).to_numpy()
        assert not pd.isna(s).any(), "every benign row must have a source label"
        for so in SOURCES:
            keep = np.flatnonzero(s == so)
            res = audit.benign_batch_separability(X[keep], b[keep], n_perm=a.n_perm, seed=0, n_jobs=a.n_jobs)
            for r in res.to_dict("records"):
                rows.append({"view": v, "source": so, **r})
                logging.info("%-13s %-12s %-6s n=%d/%d AUROC %.3f p=%.4f", v, so, r["classifier"], r["n_batch0"],
                             r["n_batch1"], r["observed_auroc"], r.get("p_perm", float("nan")))
    out = pd.DataFrame(rows)
    path = ResultsWriter.write_summary(out, OUT / "t36_within_source_batch.csv")
    record(name="t36_within_source_batch",
           purpose="Second review, Major 4: benign-only batch test (Table 6 estimators) within one benign source "
                   "(PortableApps / installer / other, by file name), removing the difference in source composition "
                   "between the two partitions.",
           config_used={"views": VIEWS, "sources": SOURCES, "source_labels": "results/p18/t35_benign_sources.csv",
                        "classifiers": ["rf", "logreg"], "folds": 5, "seed": 0, "n_perm": a.n_perm,
                        "estimator": "effdim.audit.benign_batch_separability"},
           outputs=[str(path)], notes="Benign rows only; no detector, no family label. Not used for model selection.")
    print(out.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
