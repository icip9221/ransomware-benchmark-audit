"""T12 — filter-vs-none significance counts at the correct inferential unit (Phase 8; second-audit A4).

Every "significantly worse in N of 20 cells" statement in the reports is a
**fold-level** count: the paired Wilcoxon runs over the 125 M1 folds, which are
25 held-out families x 5 goodware folds. The 5 folds sharing a held-out family
share 100% of their ransomware test rows, so they are not independent — the
fold-level test is pseudoreplicated and its p-values are anti-conservative.

`rq1_selector_stats_two_levels.py` already computes both levels, but its tally includes
`combined4` as a fifth view (25 cells per filter), while the headline statements
are "of 20" over the four individual views. This script emits exactly the two
scopes the paper needs, side by side, so the primary number can be the
family-level one (n = 25 independent held-out families) and the fold-level one
can be reported as a secondary, anti-conservative sensitivity.

Direction is taken from the median paired difference, falling back to the mean
paired difference when the median is exactly zero (which happens when most folds
tie).

Pure re-read of results/p7/t3_stats_two_levels.csv — fits nothing, touches no
test data.

Output: results/p8/t12_significance_by_level.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from effdim.experiment import DEFAULT_VIEWS, ResultsWriter

logger = logging.getLogger(__name__)

SCOPES = {
    "four_views": list(DEFAULT_VIEWS),          # the 20 cells the papers' "of 20" refers to
    "incl_combined4": list(DEFAULT_VIEWS) + ["combined4"],
}


def counts(stats: pd.DataFrame, views: list[str]) -> pd.DataFrame:
    d = stats[stats.view.isin(views)]
    rows = []
    for level in ("fold", "family"):
        for filt, g in d.groupby("filter"):
            sig = g[f"{level}_sig"]
            # Direction must come from the same paired quantity the Wilcoxon test is
            # computed on. This used `delta_median` -- median(filter) - median(none),
            # an unpaired statistic -- which disagreed in sign with the paired median in
            # five cells and changed the headline count from 7/2 to 6/3. Where the paired
            # median is exactly zero (ties dominate, yet the test is still significant)
            # the paired mean breaks the tie; the unpaired form is never consulted.
            paired = g[f"{level}_median_paired_diff"]
            direction = paired.where(paired != 0, g[f"{level}_mean_paired_diff"])
            rows.append({
                "level": level, "unit": "125 folds" if level == "fold" else "25 families",
                "filter": filt, "n_cells": int(len(g)),
                "sig_worse": int((sig & (direction < 0)).sum()),
                "sig_better": int((sig & (direction > 0)).sum()),
                "n_sig": int(sig.sum()),
            })
    return pd.DataFrame(rows)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stats", type=Path, default=Path("results/p7/t3_stats_two_levels.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/p8"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    stats = pd.read_csv(a.stats)
    frames = [counts(stats, v).assign(scope=name) for name, v in SCOPES.items()]
    out = pd.concat(frames, ignore_index=True)[
        ["scope", "level", "unit", "filter", "n_cells", "sig_worse", "sig_better", "n_sig"]
    ].sort_values(["scope", "level", "filter"])

    out_dir = (a.out_dir / "dryrun") if a.dry_run else a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ResultsWriter.write_summary(out, out_dir / "t12_significance_by_level.csv")

    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    four = out[out.scope == "four_views"]
    for filt in ("oracle_a", "mfs", "chi2_topk"):
        f = four[four["filter"] == filt]
        fold = f[f.level == "fold"].iloc[0]
        fam = f[f.level == "family"].iloc[0]
        print(f"\n{filt}: fold-level {fold.sig_worse} worse / {fold.sig_better} better of 20; "
              f"family-level {fam.sig_worse} worse / {fam.sig_better} better of 20")


if __name__ == "__main__":
    main()
