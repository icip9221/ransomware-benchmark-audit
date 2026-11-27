# p63_wilcoxon.csv — which file is canonical

`p63_wilcoxon.csv` is the **2026-09-18** run. Two columns differ from the
earlier file kept beside it:

* `cliffs_delta` is now Cliff's delta proper — P(a>b) − P(a<b) over all
  125×125 cross pairs. In the superseded file this column held the **paired
  sign statistic**, (#positive − #negative)/n over the 125 paired
  differences, bit-for-bit identical to the `paired_sign_stat` column the
  current script emits separately. The two differ by up to 0.69, and the
  paper had quoted the sign statistic under the name Cliff's delta while its
  own Section 4.7 promised the opposite.
* `direction` is now taken from the paired median (falling back to the
  paired mean on exact ties) rather than from `median(filter) − median(none)`.
  39 rows change label, 4 of them significant. Nothing consumed this column.

Every other column is identical to machine precision, so no other published
number moves.

`p63_wilcoxon_SUPERSEDED_cliffs_was_sign_stat.csv` is kept because
`results/` is append-only. **Do not cite it.** See Appendix C.3.
