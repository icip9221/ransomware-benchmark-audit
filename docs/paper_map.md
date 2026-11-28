# Paper-to-code map

Where every table, figure and supplementary section of *What a Family-Disjoint Ransomware Benchmark Measures* comes from, how the scripts are named, and which scripts touched the official test set.

## Script names

Scripts in `experiments/` are named after the part of the paper they serve:

| Prefix | Meaning |
|---|---|
| `pipeline_` | the main pipeline: parameter lock, LOFO grid (M1), the single holdout scoring (M3) |
| `rq1_` … `rq6_` | the research question of the same number (Sections 5.1–5.6) |
| `stats_` | shared statistics (bootstrap intervals, equivalence tests, mixed models) |
| `review1_`, `review2_` | quantities asked for by the first and second review |
| `supp_` | tables that appear only in the supplement |
| `report_` | summaries, figures and the number audit |
| `tool_`, `audit_split.py` | the reusable audit tool and its regression check |

The scripts were renamed for the release, after the tag `submission-v2`; only the file
names changed, not the code. Three things keep their original names, because they are
records of what was run:
- the entry names in `results/m3_posthoc/manifest.json` and in Supplementary Section S9
  (S9 gives the current script of every entry);
- the names the scripts pass to `effdim.posthoc.record()`, so a rerun appends to the same history;
- the result files in `results/`, which are named after the original scripts (for example,
  `rq1_dead_feature_sample_size_null.py` writes `results/p17/t25_*.csv`).

Commit hashes in the manifest refer to the project's development history; the released
snapshot is its final state. Short identifiers used in the supplement (such as t2 or p65)
are the original names in the table below.

| Current script | Name until submission-v2 | Role | Where in the paper |
|---|---|---|---|
| `audit_split.py` | `audit_split.py` | tool | unchanged (named in the paper) |
| `pipeline_holdout_m3.py` | `m3_holdout.py` | pipeline | §4.2 official holdout (scored once) |
| `pipeline_lock_params.py` | `lock_params.py` | pipeline | §4.1 locked parameters |
| `pipeline_lofo_m1.py` | `e3_filters_lofo.py` | pipeline | §4.2 LOFO grid; S1 |
| `pipeline_lofo_summaries.py` | `e4_e5_from_logs.py` | pipeline | LOFO summaries (E4/E5) |
| `report_figures.py` | `p71_figures_v2.py` | reporting | Supplementary Figures S1–S5; earlier versions of the main-text figures |
| `review1_residual_quantities.py` | `t34_review_residuals.py` | review | §5.2/§5.6 residual quantities; S14.11-12 |
| `review2_quantities.py` | `t35_review_v2.py` | review | §5.2; §3.1; S14.13-14 |
| `rq1_dead_feature_sample_size_null.py` | `t25_dead_null.py` | RQ1 | §5.1; S14.1 |
| `rq1_effective_dimension.py` | `e7_effdim.py` | RQ1 | §5.1 PCA counts |
| `rq1_feature_taxonomy.py` | `e1_taxonomy.py` | RQ1 | §5.1 taxonomy; Table S7.1 |
| `rq1_mfs_audit.py` | `p6_audit_rq3.py` | RQ1 | MFS checks; benign clause |
| `rq1_per_family_recall.py` | `e6_per_family.py` | RQ1 | per-family recall (first version) |
| `rq1_per_family_recall_full.py` | `p64_per_family_full.py` | RQ1 | S2; Figure 7a per-family recall |
| `rq1_pipeline_order_lofo.py` | `t14_order_effect_m1.py` | RQ1 | S8 pipeline order |
| `rq1_predict_dead_features.py` | `e2_predict_dead.py` | RQ1 | §5.1 train-only predictors; Table S7.2 |
| `rq1_selector_first_primary.py` | `t30_selfirst_primary.py` | RQ1 | §5.1 Table 4; S14.7 |
| `rq1_selector_significance_by_unit.py` | `t12_significance_by_level.py` | RQ1 | §5.1 legacy counts |
| `rq1_selector_stats_two_levels.py` | `t3_two_level_stats.py` | RQ1 | §5.1 legacy counts |
| `rq1_selector_wilcoxon.py` | `p63_wilcoxon.py` | RQ1 | earlier selector tests |
| `rq2_duplicate_vectors.py` | `t29_duplicates_grouped.py` | RQ2/RQ3 | Table 2; §5.2; §5.3; S14.5 |
| `rq2_family_cluster_bootstrap.py` | `t27_cluster_bootstrap.py` | RQ2 | §5.2; S14.3 |
| `rq2_family_threshold_null.py` | `t26_threshold_null.py` | RQ2 | §5.2 Figure 8a; S14.2 |
| `rq2_gap_by_metric.py` | `p61_gap_by_metric.py` | RQ2 | §5.2 gap; S3 |
| `rq2_gap_never_fitted.py` | `t32_gap_unseen.py` | RQ2 | §5.2; S14.6 |
| `rq2_holdout_full_train_refit.py` | `t6_m3_full_train_refit.py` | RQ2 | Limitations (85% vs full fit) |
| `rq2_leave_k_families_out.py` | `t1_lkfo.py` | RQ2 | §5.2; Supplementary Figure S5 |
| `rq2_lofo_prior_corrected_mcc.py` | `p61_m1_prior_mcc.py` | RQ2 | §5.2 prior reweighting; S3 |
| `rq2_per_family_auroc.py` | `t11_per_family_auroc.py` | RQ2 | §5.2 Table 5 |
| `rq2_pooling_vs_diversity.py` | `t13_pooling_isolation.py` | RQ2 | §5.2 pooling and diversity contrasts |
| `rq2_threshold_decomposition_first.py` | `p61_threshold_decomposition.py` | RQ2 | first threshold decomposition |
| `rq2_threshold_vs_ranking.py` | `t15_threshold_vs_ranking.py` | RQ2 | §5.2 Table 5 |
| `rq3_batch_null_and_debug_ablation.py` | `t5_debug_ablation_and_batch_null.py` | RQ3 | §5.3 Table 6; Table S7.4 |
| `rq3_batch_permutation_2000.py` | `t21_batch_perm_2000.py` | RQ3 | §5.3; S13 |
| `rq3_batch_vs_family_shift.py` | `p61b_batch_vs_family_shift.py` | RQ3 | first benign-only batch test |
| `rq3_opcode_batch.py` | `t23_ngram_batch.py` | RQ3 | §5.3 opcode views; S13 |
| `rq3_within_source_batch.py` | `t36_within_source_batch.py` | RQ3 | §5.3; S14.14 |
| `rq4_ablation_curve.py` | `t16_ablation_curve.py` | RQ4 | §5.4 Table 7; S10 |
| `rq4_combined_artifact_ablation.py` | `t2_combined4_ablation.py` | RQ4 | §5.4; Table S7.6 |
| `rq4_combined_view.py` | `p65_combined4.py` | RQ4 | §5.4 combined view (first evaluation) |
| `rq4_empty_import_opcode.py` | `t24_empty_import_opcode.py` | RQ4 | §5.4 empty imports |
| `rq4_empty_import_training.py` | `t4_empty_shortcut.py` | RQ4 | §5.4 empty imports; Table S7.5 |
| `rq4_empty_vectors_holdout.py` | `p67_empty_and_lofo_dead_by_family.py` | RQ4 | empty-vector split on the holdout |
| `rq4_empty_vectors_lofo.py` | `e8_no_empty.py` | RQ4 | empty-vector sensitivity (LOFO) |
| `rq4_header_ablation.py` | `p62_header_ablation.py` | RQ4 | §5.3 FPR change; Table S7.4 |
| `rq4_import_shortcut.py` | `t17_import_shortcut.py` | RQ4 | §5.4 Table 8 |
| `rq4_random_removal_null.py` | `t10_ablation_null.py` | RQ4 | §5.4; Table S7.7 |
| `rq4_random_removal_null_500.py` | `t31_ablation_null_ext.py` | RQ4 | §5.4 Figure 8b; S14.8 |
| `rq4_residual_batch.py` | `t9_residual_batch.py` | RQ4 | §5.4; Table S7.8 |
| `rq4_wave_transfer.py` | `t18_wave_transfer.py` | RQ4 | §5.4 wave scores; S6 |
| `rq5_published_detector.py` | `t33_moreira_ensemble.py` | RQ5 | §5.5 Table 9; S14.10 |
| `rq6_bodmas_benign_batch.py` | `e8_bodmas_batch.py` | RQ6 | §5.6 Table 10; S5 |
| `rq6_bodmas_crossed.py` | `e10_bodmas_crossed.py` | RQ6 | §5.6 Table 13; S14.9 |
| `rq6_bodmas_family_time.py` | `e9_bodmas_family_disjoint.py` | RQ6 | §5.6 Tables 11-12; S12 |
| `rq6_bodmas_group_sizes.py` | `t28_bodmas_unbalanced.py` | RQ6 | §5.6; S14.4 |
| `stats_bootstrap_intervals.py` | `t20_bootstrap_ci.py` | statistics | S13 |
| `stats_equivalence_mixedlm.py` | `t19_equivalence_mixedlm.py` | statistics | TOST; wave mixed model (Table S6.1) |
| `supp_cost_closedset_seeds.py` | `p66_missing_tables.py` | supplement | S4 cost; closed set; seed spread |
| `tool_audit_regression.py` | `t22_audit_regression.py` | tool | audit_split regression test |

## Tables, figures and sections

Table and figure numbers are those of the submitted manuscript; S-numbers are those of its Supplementary Material.
Paths are relative to the repository root; `results/pN/` holds the outputs of project
phase N.

### Main text

| Paper item | Script(s) in `experiments/` | Result file(s) |
|---|---|---|
| Table 1, data counts | `effdim/load.py` | (counts asserted in `tests/test_load.py`) |
| Table 2, integrity and duplicate vectors | `rq2_duplicate_vectors.py` | `results/p17/t29_integrity.csv` |
| Table 3, provenance of the analyses | editorial; registry below | `results/m3_posthoc/manifest.json` |
| §5.1 (RQ1) taxonomy, dead-on-test shares, PCA counts | `rq1_feature_taxonomy.py`, `rq1_effective_dimension.py` | `results/e1_taxonomy.csv`, `results/e7_effdim.csv` |
| §5.1 sample-size null for dead columns | `rq1_dead_feature_sample_size_null.py` | `results/p17/t25_*.csv` |
| §5.1 train-only predictors of death (AUROC 0.885–0.958) | `rq1_predict_dead_features.py` | `results/e2_auroc.csv` |
| Table 4, selector comparisons; TOST counts | `pipeline_lofo_m1.py` (`--tag-suffix _selfirst_lock`), `rq1_selector_first_primary.py`; legacy `rq1_selector_stats_two_levels.py`, `rq1_selector_significance_by_unit.py`, `stats_equivalence_mixedlm.py` | `results/p17/t30_table2.csv`, `t30_tost.csv`, `t30_m1_two_levels.csv` |
| §5.1 Thanos family, benign-clause ablation | `rq1_per_family_recall_full.py`; `pipeline_lofo_m1.py` (tag `mfs_d1.01`) | `results/p6/p64_per_family_full.csv`; `results/e3/*mfs_d1.01*` |
| §5.2 (RQ2) LOFO-to-holdout gap, prior reweighting | `rq2_lofo_prior_corrected_mcc.py`, `rq2_gap_by_metric.py` | `results/p6/p61_gap_by_metric.csv` |
| §5.2 balanced accuracy, family-cluster bootstrap | `rq2_family_cluster_bootstrap.py`, `review1_residual_quantities.py` | `results/p17/t27_*.csv`, `t34_balanced_accuracy.csv` |
| §5.2 leave-k-families-out curve (Supplementary Figure S5) | `rq2_leave_k_families_out.py` | `results/p7/t1_lkfo_summary.csv` |
| §5.2 pooling and training-diversity contrasts, draw-level TOST | `rq2_pooling_vs_diversity.py`, `review1_residual_quantities.py` | `results/p8/t13_*.csv`, `results/p17/t34_draw_tost.csv` |
| §5.2 duplicates and never-fitted files | `rq2_duplicate_vectors.py`, `rq2_gap_never_fitted.py` | `results/p17/t29_*.csv`, `t32_*.csv` |
| Table 5, ranking and thresholds | `rq2_per_family_auroc.py`, `rq2_threshold_vs_ranking.py`, `rq2_family_threshold_null.py`, `review1_residual_quantities.py` | `results/p8/t11_*.csv`, `results/p11/t15_summary.csv`, `results/p17/t26_*.csv`, `t34_table3_iqr.csv` |
| Table 6, benign-only batch test (RQ3) | `rq3_batch_null_and_debug_ablation.py`, `stats_bootstrap_intervals.py`, `rq3_batch_permutation_2000.py`, `rq3_opcode_batch.py` | `results/p7/t5_batch_null.csv`, `results/p16/t20_batch_bootstrap.csv`, `t21_batch_null_2000_*.csv`, `t23_ngram_batch_*.csv` |
| §5.3 grouped and de-duplicated batch test | `rq2_duplicate_vectors.py` | `results/p17/t29_*.csv` |
| §5.3 header resource-size ablation (FPR 3.0% → 9.0%) | `rq4_header_ablation.py`, `rq3_batch_null_and_debug_ablation.py`, `stats_bootstrap_intervals.py` | `results/m3_posthoc/p62_*.csv`, `results/p16/t20_ablation_fpr_wilson_by_filter.csv` |
| §5.4 (RQ4) combined-view ablation and matched nulls | `rq4_combined_view.py`, `rq4_combined_artifact_ablation.py`, `rq4_random_removal_null.py`, `rq4_random_removal_null_500.py`, `rq4_residual_batch.py` | `results/m3_posthoc/t2_combined4_ablation.csv`, `results/p8/t10_*.csv`, `results/p17/t31_*.csv`, `results/p8/t9_residual_batch.csv` |
| Table 7, later ablation curve | `rq4_ablation_curve.py` | `results/p13/t16_summary.csv` |
| Table 8, empty imports | `rq4_import_shortcut.py`, `rq4_empty_import_training.py`, `rq4_empty_vectors_holdout.py`, `rq4_empty_import_opcode.py` | `results/p13/t17_*.csv`, `results/m3_posthoc/t4_empty_shortcut.csv`, `results/p16/t24_*.csv` |
| §5.4 benign-derived wave scores | `rq4_wave_transfer.py`, `stats_equivalence_mixedlm.py` | `results/p14/t18_*.csv`, `results/p15/t19_mixedlm.csv` |
| Table 9, the benchmark authors' detector (RQ5) | `rq5_published_detector.py` | `results/p17/t33_*.csv` |
| Table 10, BODMAS benign-only test (RQ6) | `rq6_bodmas_benign_batch.py`, `rq6_bodmas_group_sizes.py` | `results/p10/e8_bodmas_batch*.csv`, `results/p16/e8_perm2000/`, `results/p17/t28_*.csv` |
| Table 11, BODMAS four scenarios | `rq6_bodmas_family_time.py` | `results/p16/e9_*.csv` |
| Table 12, BODMAS single-block views | `rq6_bodmas_family_time.py --blocks` | `results/p16/e9_blocks_*.csv` |
| Table 13, BODMAS crossed design | `rq6_bodmas_crossed.py` | `results/p17/e10_*.csv` |
| §5.6 partial AUROC, smallest-family interval | `review1_residual_quantities.py` | `results/p17/t34_bodmas_pauc.csv`, `t34_small_family_ci.csv` |
| §5.2 family-count-matched reference (k = 15) and recall/FPR decomposition | `review2_quantities.py` | `results/p18/t35_k15_*.csv`, `t35_recall_fpr*.csv` |
| §3.1 and §5.3 benign source composition; within-source batch test | `review2_quantities.py`, `rq3_within_source_batch.py` | `results/p18/t35_benign_source*.csv`, `t36_within_source_batch.csv` |
| Table 14, worked example | `rq4_random_removal_null_500.py`, `stats_bootstrap_intervals.py`, `rq4_ablation_curve.py`, `rq2_per_family_auroc.py` | as in those rows |

### Main-text figures

The ten figures of the submitted manuscript were drawn from the stored result files listed below with plotting code that is not part of this repository; the table gives, for each figure, the result files it plots and the scripts that computed those values. The values annotated on the figures match these files. Figures 1 and 3 are schematic diagrams and plot no data. `report_figures.py` draws earlier versions of several of these plots, and the supplementary Figures S1–S5 exactly as submitted, into `figures/` (PDF and PNG).

| Figure | Content | Result file(s) plotted | Values computed by |
|---|---|---|---|
| 1 | Evaluation protocols positioned by test-family novelty and batch control (schematic) | — | — |
| 2 | (a) Benign software sources by partition; (b, c) benign-only batch AUROC per view for random forest and logistic regression, on all benign files and within each source, with the permutation null | `results/p18/t35_benign_source_counts.csv`, `results/p7/t5_batch_null.csv`, `results/p18/t36_within_source_batch.csv` | `review2_quantities.py`, `rq3_batch_null_and_debug_ablation.py`, `rq3_within_source_batch.py` |
| 3 | Data partitions and workflow across RQ1–RQ6 (schematic) | — | — |
| 4 | Feature selection against no selection under LOFO: significant family-level contrasts per selector (a) and per view (b); the combined-view row of (b) comes from the original selector runs | `results/p17/t30_m1_two_levels.csv`, `results/p17/t30_table2.csv`; combined-view row `results/p7/t3_stats_two_levels.csv` | `pipeline_lofo_m1.py`, `rq1_selector_first_primary.py`; combined-view row `rq1_selector_stats_two_levels.py` |
| 5 | Dead-on-test columns against the 518-file training-sample nulls | `results/e1_taxonomy.csv`, `results/p17/t25_dead_null_summary.csv` | `rq1_feature_taxonomy.py`, `rq1_dead_feature_sample_size_null.py` |
| 6 | (a) LOFO-minus-holdout gap per configuration, split at leave-fifteen-families-out; (b) recall and FPR shift | `results/p18/t35_k15_gap.csv`, `results/p18/t35_recall_fpr.csv` | `review2_quantities.py` |
| 7 | (a) Per-family holdout recall for three configurations; (b) per-family AUROC over the twenty configurations | `results/p6/p64_per_family_full.csv`, `results/p8/t11_per_family_auroc.csv` | `rq1_per_family_recall_full.py`, `rq2_per_family_auroc.py` |
| 8 | Null controls: (a) family-specific oracle thresholds under permuted family labels; (b) 500-draw random-removal null | `results/p17/t26_threshold_null_draws.csv`, `results/p17/t26_threshold_null_summary.csv`, `results/p17/t31_ablation_null_ext.csv`, `results/p17/t31_ablation_null_ext_summary.csv` | `rq2_family_threshold_null.py`, `rq4_random_removal_null_500.py` |
| 9 | BODMAS scenarios as a 2 × 2 design: benign-only batch AUROC, MCC and worst-family AUROC | `results/p16/e9_batch.csv`, `results/p16/e9_holdout_metrics.csv` | `rq6_bodmas_family_time.py` |
| 10 | BODMAS crossed family × time design, MCC at the common prior | `results/p17/e10_effects.csv` | `rq6_bodmas_crossed.py` |

### Supplement

| Section | Script(s) | Result file(s) |
|---|---|---|
| S1 LOFO MCC by filter, header and entropy (legacy pipeline) | `pipeline_lofo_m1.py --legacy-order` | `results/e3/*.csv` |
| S2 DLL + random forest by family | `rq1_per_family_recall_full.py` | `results/p6/p64_per_family_full.csv` |
| S3 three-protocol comparison | `rq2_lofo_prior_corrected_mcc.py`, `rq2_gap_by_metric.py` | `results/p6/p61_*.csv` |
| S4 cost per filter | `supp_cost_closedset_seeds.py --stages cost` | `results/p6/p66_cost.csv` |
| S5 BODMAS benign-only test, full | `rq6_bodmas_benign_batch.py` | `results/p10/e8_bodmas_*.csv` |
| S6 wave transfer, full | `rq4_wave_transfer.py` | `results/p14/t18_*.csv` |
| Tables S7.1 / S7.2 taxonomy and death prediction | `rq1_feature_taxonomy.py`, `rq1_predict_dead_features.py` | `results/e1_taxonomy.csv`, `results/e2_auroc.csv` |
| Table S7.3 LOFO and holdout by selector, import views | `pipeline_lofo_m1.py`, `pipeline_holdout_m3.py` | `results/e3/`, `results/m3_results.csv` |
| Table S7.4 header ablations | `rq4_header_ablation.py`, `rq3_batch_null_and_debug_ablation.py` | `results/m3_posthoc/p62_*.csv`, `t5_*.csv` |
| Table S7.5 empty training vectors | `rq4_empty_import_training.py` | `results/m3_posthoc/t4_empty_shortcut.csv` |
| Tables S7.6–S7.8 combined-view ablation, null, residual batch | `rq4_combined_artifact_ablation.py`, `rq4_random_removal_null.py`, `rq4_residual_batch.py` | `results/m3_posthoc/t2_*.csv`, `results/p8/t10_*.csv`, `t9_*.csv` |
| S8 pipeline order, TOST, operating threshold | `rq1_pipeline_order_lofo.py`, `rq1_selector_first_primary.py`, `stats_equivalence_mixedlm.py` | `results/p9/`, `results/p17/t30_*.csv` |
| S9 test-access registry | printed from the manifests | `results/m3_posthoc/manifest.json`, `results/m3_manifest.json` |
| S10 ablation curve; Table S6.1 wave mixed model | `rq4_ablation_curve.py`, `stats_equivalence_mixedlm.py` | `results/p13/t16_summary.csv`, `results/p15/t19_mixedlm.csv` |
| Supplementary Figures S1–S5 (S11 index) | `report_figures.py` | `figures/` |
| S12 BODMAS family/time design, full | `rq6_bodmas_family_time.py` | `results/p16/e9_*.csv` |
| S13 bootstrap intervals, 2,000-permutation null | `stats_bootstrap_intervals.py`, `rq3_batch_permutation_2000.py`, `rq3_opcode_batch.py` | `results/p16/t20_*.csv`, `t21_*.csv`, `t23_*.csv` |
| S14.1–S14.12 | named in each subsection heading (`t25`–`t34`, `e10`) | `results/p17/` |
| S14.13–S14.14 | `review2_quantities.py`, `rq3_within_source_batch.py` | `results/p18/` |

## Test-set access

The protocol is enforced in code and recorded in files:

1. **The official holdout was scored once.** `pipeline_holdout_m3.py --i-am-sure` ran at commit
   `b024d2b` (`results/m3_manifest.json`, 2026-09-11T10:00:29Z). Its outputs
   `results/m3_results.csv` and `results/m3_predictions.csv` are never modified. The
   parameters it used were frozen beforehand in `configs/locked.yaml` from training-only
   LOFO runs and have not changed since. As run, selector, scaler and classifier were fit
   on 1,833 training files (85%); the remaining 15% were held for a threshold that no
   reported table uses (Supplementary S8).
2. **Every later analysis that fits or scores on the test set registers itself** through
   `effdim.posthoc.record()` in `results/m3_posthoc/manifest.json`. The manifest is
   append-only (version 2): each run adds an entry with its `run_index`, timestamp, commit
   and configuration; nothing is replaced. It holds **33 entries after the primary
   scoring (34 evaluations in total)**. An entry may contain many fits and is not one test
   query. Four entries (`t16_ablation_curve`, `t17_import_shortcut`, `t18_wave_transfer` ×2) were added retroactively on
   2026-09-17, with their real timestamps and commits, after an audit found that those
   scripts had not called `record()`; the scripts were fixed.
3. **Re-reads are not registered but are listed here.** Reading saved predictions fits
   nothing, but each re-read that shaped the text is still an adaptive use of the holdout.
4. **Test-informed choices are exploratory.** Highlighting the best of 25 combined-view
   configurations (`rq4_combined_view.py`) and choosing a view-model pair by holdout MCC
   (`rq1_per_family_recall.py`) are test-informed; the paper reports them as exploratory.

| Kind | Scripts (current names) |
|---|---|
| Fit and score on the test set (registered) | `pipeline_holdout_m3` (primary, once) and the 33 manifest entries, written by `rq2_threshold_decomposition_first`, `rq3_batch_vs_family_shift`, `rq4_header_ablation`, `rq4_combined_view`, `rq4_empty_vectors_holdout`, `rq4_combined_artifact_ablation`, `rq4_empty_import_training`, `rq3_batch_null_and_debug_ablation`, `rq2_holdout_full_train_refit`, `rq4_residual_batch`, `rq4_random_removal_null`, `rq4_ablation_curve`, `rq4_import_shortcut --ablation`, `rq4_wave_transfer`, `stats_equivalence_mixedlm` (batch permutation part), `stats_bootstrap_intervals`, `rq3_batch_permutation_2000`, `tool_audit_regression`, `rq3_opcode_batch`, `rq4_empty_import_opcode`, `rq2_duplicate_vectors`, `rq1_selector_first_primary --stage m3`, `rq4_random_removal_null_500`, `rq5_published_detector`, `rq3_within_source_batch` |
| Re-read saved test predictions or vectors only (not registered) | `rq1_per_family_recall`, `rq2_gap_by_metric`, `rq1_per_family_recall_full`, `supp_cost_closedset_seeds`, `rq1_mfs_audit`, `rq2_leave_k_families_out` (summary), `rq2_per_family_auroc`, `rq1_selector_significance_by_unit`, `rq2_pooling_vs_diversity`, `rq2_threshold_vs_ranking`, `rq4_import_shortcut` (default path), `rq2_family_threshold_null`, `rq2_family_cluster_bootstrap`, `rq2_gap_never_fitted` (holdout part), `review1_residual_quantities`, `review2_quantities` (also reads benign file names), `tool_audit_extensions_regression` (fits on the training partition only; re-reads test vectors and predictions) |
| Never touch the test set | `rq1_pipeline_order_lofo`, `rq1_dead_feature_sample_size_null`, `rq1_selector_first_primary --stage m1`, the BODMAS scripts (`rq6_*`), `report_figures` |

Two places in the library read data outside the current training fold, and both log a
warning when used: `effdim/taxonomy.py` (`ColumnTaxonomy`, descriptive taxonomy only) and
`OracleASelector` in `effdim/filters.py` (the oracle reference, which receives its
reference set explicitly). Every other selector and scaler runs inside a scikit-learn
`Pipeline` fit on the training part of the fold; `tests/test_no_leak.py` checks that
mutating the test matrix leaves the fitted selector mask unchanged.
