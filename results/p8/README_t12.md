# t12_significance_by_level.csv — which file is canonical

`t12_significance_by_level.csv` holds the **corrected** counts, produced on
2026-09-18 after `t12_significance_by_level.py` (now
`experiments/rq1_selector_significance_by_unit.py`) was fixed to take the
better/worse direction from the **paired** median (falling back to the paired
mean where ties make it exactly zero), matching the paired Wilcoxon test that
decides significance in the first place.

`t12_significance_by_level_SUPERSEDED_unpaired_direction.csv` is the earlier
output, kept because `results/` is append-only. It assigned direction from
`median(filter) − median(none)`, an unpaired statistic. Five cells disagree
in sign, and the headline Oracle-A count differs: 6 worse / 3 better there
against 7 / 2 here. **Do not cite the superseded file.** See Appendix C.3 of
the paper.

The normal append-only convention writes a timestamped file rather than
overwriting. That is right for a re-run and wrong for a correction, since it
leaves the buggy output under the canonical name — so the two files were
swapped by hand and this note records that.
