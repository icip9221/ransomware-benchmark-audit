"""E7 — Effective dimensionality (RQ4): k95, participation ratio, n_varying.

Computed per view for train (all), test (all), and each test family
separately. Family 31's near-total feature collapse on DLL/function_call
(see the exploratory data analysis) is expected and reported as-is, not
filtered out.

Output: results/e7_effdim.csv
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

from effdim.effdim import EffectiveDimensionality
from effdim.experiment import Experiment, ResultsWriter
from effdim.load import ViewLoader

logger = logging.getLogger(__name__)


class E7EffDimExperiment(Experiment):
    name = "e7_effdim"

    def run(self, args: argparse.Namespace) -> None:
        loader = ViewLoader()
        effdim = EffectiveDimensionality()
        views_to_run = args.views[:2] if args.dry_run else args.views

        rows: list[dict] = []
        for name in views_to_run:
            logger.info("E7: effective dimensionality for view '%s'", name)
            view = loader.load(name)

            rows.append({"view": name, "split": "train", "family": None, **effdim.summary(view.X_tr)})
            rows.append({"view": name, "split": "test", "family": None, **effdim.summary(view.X_te)})

            families = sorted(np.unique(view.fam_te).tolist())
            if args.dry_run:
                families = families[:2]
            for fam in families:
                fam_mask = view.fam_te == fam
                rows.append(
                    {
                        "view": name,
                        "split": "test_family",
                        "family": int(fam),
                        **effdim.summary(view.X_te[fam_mask]),
                    }
                )
            logger.info("  done: %s (%d rows so far)", name, len(rows))

        result = pd.DataFrame(rows)
        print(result.to_string(index=False))
        ResultsWriter.write_summary(result, Path("results/e7_effdim.csv"))


if __name__ == "__main__":
    E7EffDimExperiment().main()
