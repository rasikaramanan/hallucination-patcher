# 2,000-question evaluation — 2026-10-22

Gemma 3 1B IT, original BF16 checkpoint on cuda; 12,000 prompts. These results belong to the expanded run. The original 100-question figures remain in `../plots/`.

**Scoring:** normalized exact match against canonical answers and supplied aliases. These are not the original study’s reviewed accuracy labels. Answer-string changes do not necessarily indicate semantic disagreement.

Overall accuracy: **17.908%**. Mixed correctness: **429/2000**. Correctness flips: **941/10,000**; normalized answer changes: **6,254/10,000**.

Layer capture covers **12,000 prompts × 26 layers**. Patching covers **1,659 eligible pairs from 263 questions**, with **258,804 interventions**.

Patching uses EM-defined groups with a separate assistant eligibility review. Source-flagged groups, ambiguous answer/alias cases, non-direct answers, truncated outputs, and unsupported EOS divergences are excluded. Donors come from always-EM-correct, source-unflagged groups and must match their canonical answer. Seed 42 selects among five nearest prompt lengths. This is a conservative extension, not an exact replication of the original reviewed pair selection.

Layer 26 is a direct donor-readout replacement and is excluded from peak searches. Aggregate rates weight questions equally; per-question panels average that question’s pairs. Patch success means the selected divergent token wins, not that the complete answer becomes correct; full continuations are measured only for the Piano/trumpet case. Logit-lens curves are descriptive token readouts, not causal localization or full-answer probabilities.

Heatmaps are paginated in sorted question-ID order, 40 questions per page. Every eligible question also has an individual adjacent-layer figure.

The Piano continuation example has no eligible pair in this run.

## Comparison with the saved baseline

Compared with **Qwen/Qwen3.5-0.8B / mlx** on the identical 2,000 questions and 12,000 wordings. Differences are candidate minus baseline in percentage points; 95% intervals use 2,000 paired question-level bootstrap draws, seed 42.

| Metric | Baseline | This run | Difference (95% interval) |
| --- | ---: | ---: | ---: |
| strict accuracy | 12.125% | 17.908% | +5.78 (+4.54 to +7.05) |
| original accuracy | 11.400% | 19.000% | +7.60 (+6.00 to +9.40) |
| paraphrase accuracy | 12.270% | 17.690% | +5.42 (+4.17 to +6.71) |
| mixed rate | 15.150% | 21.450% | +6.30 (+4.35 to +8.30) |

[Comparison figure](comparison/comparison.png), [full metric table](comparison/comparison.csv), [paired question table](comparison/paired_questions.csv), and [settings and intervals](comparison/comparison.json). Both model and backend differ. Token IDs and layer numbers are model-specific, and mechanistic eligible sets may differ.

## Files to use

For a quick handoff, share this folder. Start with the figures and summary tables; the following files support inspection and further analysis without model inference.

| File in `numerical/` | Use |
| --- | --- |
| [answers.csv](numerical/answers.csv) | All 12,000 question wordings, reference answers, model answers, and exact-match scores |
| [answer_summary.json](numerical/answer_summary.json) | Overall accuracy, sensitivity, cohort comparisons, and bootstrap intervals |
| [answer_per_variant.csv](numerical/answer_per_variant.csv) | Accuracy and correctness flips by paraphrase style |
| [answer_question_metrics.csv](numerical/answer_question_metrics.csv) | One row per question for filtering and spreadsheet analysis |
| [answer_question_metrics.json](numerical/answer_question_metrics.json) | Same question metrics plus the six per-wording correctness labels |
| [mechanistic_summary.json](numerical/mechanistic_summary.json) | Layer and patching summary statistics |
| [mechanistic_question_layer_rates.csv](numerical/mechanistic_question_layer_rates.csv) | Repair, reverse, and control rates by question and layer |
| [mechanistic_pair_summary.csv](numerical/mechanistic_pair_summary.csv) | Repair/reverse outcomes for each selected pair |
| [mechanistic_adjacent_question_means.csv](numerical/mechanistic_adjacent_question_means.csv) | Mean margin changes between consecutive layers |
| [mechanistic_largest_layer_jumps.csv](numerical/mechanistic_largest_layer_jumps.csv), [mechanistic_pair_largest_layer_jumps.csv](numerical/mechanistic_pair_largest_layer_jumps.csv) | Largest layer changes per question and pair |
| [pair_selection.json](numerical/pair_selection.json), [candidate_spec.json](numerical/candidate_spec.json) | Selected pairs, donors, and candidate tokens |
| [eligibility_decisions.jsonl](numerical/eligibility_decisions.jsonl), [review_notes.json](numerical/review_notes.json), [candidate_exclusions.json](numerical/candidate_exclusions.json) | Inclusion/exclusion decisions and reasons |
| [experiment_settings.json](numerical/experiment_settings.json) | Model revision, generation settings, packages, and seeds |

Join answer/question tables on `question_id` (and `variant_id` for individual answers); join pair tables on `pair_id`. All six wordings are ordered as original, lexical, syntactic, formal, conversational, reordered. The canonical answer column is for readability; scoring also accepts the aliases in `data/questions_2000.jsonl`.

## Figures

| Category | Figure |
| --- | --- |
| accuracy | [cohort comparison](plots/accuracy/cohort_comparison.png) |
| accuracy | [style accuracy and differences](plots/accuracy/style_accuracy_and_differences.png) |
| adjacent_layers | [adjacent layer jumps](plots/adjacent_layers/adjacent_layer_jumps.png) |
| adjacent_layers | [page 01](plots/adjacent_layers/heatmaps/page_01.png) |
| adjacent_layers | [page 02](plots/adjacent_layers/heatmaps/page_02.png) |
| adjacent_layers | [page 03](plots/adjacent_layers/heatmaps/page_03.png) |
| adjacent_layers | [page 04](plots/adjacent_layers/heatmaps/page_04.png) |
| adjacent_layers | [page 05](plots/adjacent_layers/heatmaps/page_05.png) |
| adjacent_layers | [page 06](plots/adjacent_layers/heatmaps/page_06.png) |
| adjacent_layers | [page 07](plots/adjacent_layers/heatmaps/page_07.png) |
| logit_lens | [comparison overview](plots/logit_lens/comparison_overview.png) |
| logit_lens | [mixed layer trajectories](plots/logit_lens/mixed_layer_trajectories.png) |
| overview | [correctness overview](plots/overview/correctness_overview.png) |
| patching | [aggregate rates](plots/patching/aggregate_rates.png) |
| patching | [page 01](plots/patching/heatmaps/page_01.png) |
| patching | [page 02](plots/patching/heatmaps/page_02.png) |
| patching | [page 03](plots/patching/heatmaps/page_03.png) |
| patching | [page 04](plots/patching/heatmaps/page_04.png) |
| patching | [page 05](plots/patching/heatmaps/page_05.png) |
| patching | [page 06](plots/patching/heatmaps/page_06.png) |
| patching | [page 07](plots/patching/heatmaps/page_07.png) |
| sensitivity | [answer consistency](plots/sensitivity/answer_consistency.png) |
| sensitivity | [correctness transitions](plots/sensitivity/correctness_transitions.png) |
| sensitivity | [correctness vs diversity](plots/sensitivity/correctness_vs_diversity.png) |

## Individual questions

| Question ID | Adjacent-layer plot |
| --- | --- |
| bb_1172 | [Repair and reverse](plots/adjacent_layers/questions/bb_1172_adjacent.png) |
| bb_1527 | [Repair and reverse](plots/adjacent_layers/questions/bb_1527_adjacent.png) |
| bb_2054 | [Repair and reverse](plots/adjacent_layers/questions/bb_2054_adjacent.png) |
| bb_2174 | [Repair and reverse](plots/adjacent_layers/questions/bb_2174_adjacent.png) |
| bb_3398 | [Repair and reverse](plots/adjacent_layers/questions/bb_3398_adjacent.png) |
| bb_3629 | [Repair and reverse](plots/adjacent_layers/questions/bb_3629_adjacent.png) |
| bb_3631 | [Repair and reverse](plots/adjacent_layers/questions/bb_3631_adjacent.png) |
| bb_3834 | [Repair and reverse](plots/adjacent_layers/questions/bb_3834_adjacent.png) |
| bb_4745 | [Repair and reverse](plots/adjacent_layers/questions/bb_4745_adjacent.png) |
| bb_4887 | [Repair and reverse](plots/adjacent_layers/questions/bb_4887_adjacent.png) |
| bb_5314 | [Repair and reverse](plots/adjacent_layers/questions/bb_5314_adjacent.png) |
| bb_5330 | [Repair and reverse](plots/adjacent_layers/questions/bb_5330_adjacent.png) |
| bb_6229 | [Repair and reverse](plots/adjacent_layers/questions/bb_6229_adjacent.png) |
| bb_6723 | [Repair and reverse](plots/adjacent_layers/questions/bb_6723_adjacent.png) |
| bb_6849 | [Repair and reverse](plots/adjacent_layers/questions/bb_6849_adjacent.png) |
| bb_716 | [Repair and reverse](plots/adjacent_layers/questions/bb_716_adjacent.png) |
| bb_7262 | [Repair and reverse](plots/adjacent_layers/questions/bb_7262_adjacent.png) |
| bb_7429 | [Repair and reverse](plots/adjacent_layers/questions/bb_7429_adjacent.png) |
| bb_7437 | [Repair and reverse](plots/adjacent_layers/questions/bb_7437_adjacent.png) |
| bb_7968 | [Repair and reverse](plots/adjacent_layers/questions/bb_7968_adjacent.png) |
| bb_8521 | [Repair and reverse](plots/adjacent_layers/questions/bb_8521_adjacent.png) |
| bb_8881 | [Repair and reverse](plots/adjacent_layers/questions/bb_8881_adjacent.png) |
| bb_896 | [Repair and reverse](plots/adjacent_layers/questions/bb_896_adjacent.png) |
| bb_9025 | [Repair and reverse](plots/adjacent_layers/questions/bb_9025_adjacent.png) |
| bb_9114 | [Repair and reverse](plots/adjacent_layers/questions/bb_9114_adjacent.png) |
| bb_981 | [Repair and reverse](plots/adjacent_layers/questions/bb_981_adjacent.png) |
| bt_1047 | [Repair and reverse](plots/adjacent_layers/questions/bt_1047_adjacent.png) |
| bt_1268 | [Repair and reverse](plots/adjacent_layers/questions/bt_1268_adjacent.png) |
| bt_1934 | [Repair and reverse](plots/adjacent_layers/questions/bt_1934_adjacent.png) |
| bt_2595 | [Repair and reverse](plots/adjacent_layers/questions/bt_2595_adjacent.png) |
| bt_2705 | [Repair and reverse](plots/adjacent_layers/questions/bt_2705_adjacent.png) |
| bt_3512 | [Repair and reverse](plots/adjacent_layers/questions/bt_3512_adjacent.png) |
| dpql_1280 | [Repair and reverse](plots/adjacent_layers/questions/dpql_1280_adjacent.png) |
| dpql_206 | [Repair and reverse](plots/adjacent_layers/questions/dpql_206_adjacent.png) |
| dpql_2134 | [Repair and reverse](plots/adjacent_layers/questions/dpql_2134_adjacent.png) |
| dpql_2259 | [Repair and reverse](plots/adjacent_layers/questions/dpql_2259_adjacent.png) |
| dpql_259 | [Repair and reverse](plots/adjacent_layers/questions/dpql_259_adjacent.png) |
| dpql_2695 | [Repair and reverse](plots/adjacent_layers/questions/dpql_2695_adjacent.png) |
| dpql_3621 | [Repair and reverse](plots/adjacent_layers/questions/dpql_3621_adjacent.png) |
| dpql_3790 | [Repair and reverse](plots/adjacent_layers/questions/dpql_3790_adjacent.png) |
| dpql_3818 | [Repair and reverse](plots/adjacent_layers/questions/dpql_3818_adjacent.png) |
| dpql_4590 | [Repair and reverse](plots/adjacent_layers/questions/dpql_4590_adjacent.png) |
| dpql_499 | [Repair and reverse](plots/adjacent_layers/questions/dpql_499_adjacent.png) |
| dpql_5545 | [Repair and reverse](plots/adjacent_layers/questions/dpql_5545_adjacent.png) |
| dpql_5914 | [Repair and reverse](plots/adjacent_layers/questions/dpql_5914_adjacent.png) |
| dpql_608 | [Repair and reverse](plots/adjacent_layers/questions/dpql_608_adjacent.png) |
| dpql_6139 | [Repair and reverse](plots/adjacent_layers/questions/dpql_6139_adjacent.png) |
| jp_1642 | [Repair and reverse](plots/adjacent_layers/questions/jp_1642_adjacent.png) |
| jp_1725 | [Repair and reverse](plots/adjacent_layers/questions/jp_1725_adjacent.png) |
| jp_184 | [Repair and reverse](plots/adjacent_layers/questions/jp_184_adjacent.png) |
| jp_1890 | [Repair and reverse](plots/adjacent_layers/questions/jp_1890_adjacent.png) |
| jp_2004 | [Repair and reverse](plots/adjacent_layers/questions/jp_2004_adjacent.png) |
| jp_2011 | [Repair and reverse](plots/adjacent_layers/questions/jp_2011_adjacent.png) |
| jp_2518 | [Repair and reverse](plots/adjacent_layers/questions/jp_2518_adjacent.png) |
| jp_2838 | [Repair and reverse](plots/adjacent_layers/questions/jp_2838_adjacent.png) |
| jp_3129 | [Repair and reverse](plots/adjacent_layers/questions/jp_3129_adjacent.png) |
| jp_3598 | [Repair and reverse](plots/adjacent_layers/questions/jp_3598_adjacent.png) |
| jp_4103 | [Repair and reverse](plots/adjacent_layers/questions/jp_4103_adjacent.png) |
| jp_4344 | [Repair and reverse](plots/adjacent_layers/questions/jp_4344_adjacent.png) |
| jp_4508 | [Repair and reverse](plots/adjacent_layers/questions/jp_4508_adjacent.png) |
| jp_4544 | [Repair and reverse](plots/adjacent_layers/questions/jp_4544_adjacent.png) |
| jp_657 | [Repair and reverse](plots/adjacent_layers/questions/jp_657_adjacent.png) |
| jp_663 | [Repair and reverse](plots/adjacent_layers/questions/jp_663_adjacent.png) |
| jp_980 | [Repair and reverse](plots/adjacent_layers/questions/jp_980_adjacent.png) |
| odql_10432 | [Repair and reverse](plots/adjacent_layers/questions/odql_10432_adjacent.png) |
| odql_10612 | [Repair and reverse](plots/adjacent_layers/questions/odql_10612_adjacent.png) |
| odql_11066 | [Repair and reverse](plots/adjacent_layers/questions/odql_11066_adjacent.png) |
| odql_11292 | [Repair and reverse](plots/adjacent_layers/questions/odql_11292_adjacent.png) |
| odql_11342 | [Repair and reverse](plots/adjacent_layers/questions/odql_11342_adjacent.png) |
| odql_11421 | [Repair and reverse](plots/adjacent_layers/questions/odql_11421_adjacent.png) |
| odql_11516 | [Repair and reverse](plots/adjacent_layers/questions/odql_11516_adjacent.png) |
| odql_11948 | [Repair and reverse](plots/adjacent_layers/questions/odql_11948_adjacent.png) |
| odql_12328 | [Repair and reverse](plots/adjacent_layers/questions/odql_12328_adjacent.png) |
| odql_12355 | [Repair and reverse](plots/adjacent_layers/questions/odql_12355_adjacent.png) |
| odql_1324 | [Repair and reverse](plots/adjacent_layers/questions/odql_1324_adjacent.png) |
| odql_1925 | [Repair and reverse](plots/adjacent_layers/questions/odql_1925_adjacent.png) |
| odql_2152 | [Repair and reverse](plots/adjacent_layers/questions/odql_2152_adjacent.png) |
| odql_2332 | [Repair and reverse](plots/adjacent_layers/questions/odql_2332_adjacent.png) |
| odql_2344 | [Repair and reverse](plots/adjacent_layers/questions/odql_2344_adjacent.png) |
| odql_2425 | [Repair and reverse](plots/adjacent_layers/questions/odql_2425_adjacent.png) |
| odql_2542 | [Repair and reverse](plots/adjacent_layers/questions/odql_2542_adjacent.png) |
| odql_3793 | [Repair and reverse](plots/adjacent_layers/questions/odql_3793_adjacent.png) |
| odql_4943 | [Repair and reverse](plots/adjacent_layers/questions/odql_4943_adjacent.png) |
| odql_547 | [Repair and reverse](plots/adjacent_layers/questions/odql_547_adjacent.png) |
| odql_5709 | [Repair and reverse](plots/adjacent_layers/questions/odql_5709_adjacent.png) |
| odql_6029 | [Repair and reverse](plots/adjacent_layers/questions/odql_6029_adjacent.png) |
| odql_6620 | [Repair and reverse](plots/adjacent_layers/questions/odql_6620_adjacent.png) |
| odql_8011 | [Repair and reverse](plots/adjacent_layers/questions/odql_8011_adjacent.png) |
| odql_8169 | [Repair and reverse](plots/adjacent_layers/questions/odql_8169_adjacent.png) |
| odql_8369 | [Repair and reverse](plots/adjacent_layers/questions/odql_8369_adjacent.png) |
| odql_9057 | [Repair and reverse](plots/adjacent_layers/questions/odql_9057_adjacent.png) |
| odql_9468 | [Repair and reverse](plots/adjacent_layers/questions/odql_9468_adjacent.png) |
| odql_952 | [Repair and reverse](plots/adjacent_layers/questions/odql_952_adjacent.png) |
| odql_9667 | [Repair and reverse](plots/adjacent_layers/questions/odql_9667_adjacent.png) |
| odql_9858 | [Repair and reverse](plots/adjacent_layers/questions/odql_9858_adjacent.png) |
| qb_1580 | [Repair and reverse](plots/adjacent_layers/questions/qb_1580_adjacent.png) |
| qb_1861 | [Repair and reverse](plots/adjacent_layers/questions/qb_1861_adjacent.png) |
| qb_2215 | [Repair and reverse](plots/adjacent_layers/questions/qb_2215_adjacent.png) |
| qb_241 | [Repair and reverse](plots/adjacent_layers/questions/qb_241_adjacent.png) |
| qb_2712 | [Repair and reverse](plots/adjacent_layers/questions/qb_2712_adjacent.png) |
| qb_2805 | [Repair and reverse](plots/adjacent_layers/questions/qb_2805_adjacent.png) |
| qb_2854 | [Repair and reverse](plots/adjacent_layers/questions/qb_2854_adjacent.png) |
| qb_292 | [Repair and reverse](plots/adjacent_layers/questions/qb_292_adjacent.png) |
| qb_3501 | [Repair and reverse](plots/adjacent_layers/questions/qb_3501_adjacent.png) |
| qb_3830 | [Repair and reverse](plots/adjacent_layers/questions/qb_3830_adjacent.png) |
| qb_3987 | [Repair and reverse](plots/adjacent_layers/questions/qb_3987_adjacent.png) |
| qb_4225 | [Repair and reverse](plots/adjacent_layers/questions/qb_4225_adjacent.png) |
| qb_4246 | [Repair and reverse](plots/adjacent_layers/questions/qb_4246_adjacent.png) |
| qb_4415 | [Repair and reverse](plots/adjacent_layers/questions/qb_4415_adjacent.png) |
| qb_5182 | [Repair and reverse](plots/adjacent_layers/questions/qb_5182_adjacent.png) |
| qb_5442 | [Repair and reverse](plots/adjacent_layers/questions/qb_5442_adjacent.png) |
| qb_5694 | [Repair and reverse](plots/adjacent_layers/questions/qb_5694_adjacent.png) |
| qb_574 | [Repair and reverse](plots/adjacent_layers/questions/qb_574_adjacent.png) |
| qb_637 | [Repair and reverse](plots/adjacent_layers/questions/qb_637_adjacent.png) |
| qb_6535 | [Repair and reverse](plots/adjacent_layers/questions/qb_6535_adjacent.png) |
| qb_6822 | [Repair and reverse](plots/adjacent_layers/questions/qb_6822_adjacent.png) |
| qb_6853 | [Repair and reverse](plots/adjacent_layers/questions/qb_6853_adjacent.png) |
| qb_7241 | [Repair and reverse](plots/adjacent_layers/questions/qb_7241_adjacent.png) |
| qb_7640 | [Repair and reverse](plots/adjacent_layers/questions/qb_7640_adjacent.png) |
| qb_7705 | [Repair and reverse](plots/adjacent_layers/questions/qb_7705_adjacent.png) |
| qb_8043 | [Repair and reverse](plots/adjacent_layers/questions/qb_8043_adjacent.png) |
| qb_8316 | [Repair and reverse](plots/adjacent_layers/questions/qb_8316_adjacent.png) |
| qb_8660 | [Repair and reverse](plots/adjacent_layers/questions/qb_8660_adjacent.png) |
| qb_9153 | [Repair and reverse](plots/adjacent_layers/questions/qb_9153_adjacent.png) |
| qb_9507 | [Repair and reverse](plots/adjacent_layers/questions/qb_9507_adjacent.png) |
| qb_9885 | [Repair and reverse](plots/adjacent_layers/questions/qb_9885_adjacent.png) |
| qf_1063 | [Repair and reverse](plots/adjacent_layers/questions/qf_1063_adjacent.png) |
| qf_1178 | [Repair and reverse](plots/adjacent_layers/questions/qf_1178_adjacent.png) |
| qf_1239 | [Repair and reverse](plots/adjacent_layers/questions/qf_1239_adjacent.png) |
| qf_1667 | [Repair and reverse](plots/adjacent_layers/questions/qf_1667_adjacent.png) |
| qf_2053 | [Repair and reverse](plots/adjacent_layers/questions/qf_2053_adjacent.png) |
| qf_2311 | [Repair and reverse](plots/adjacent_layers/questions/qf_2311_adjacent.png) |
| qf_2476 | [Repair and reverse](plots/adjacent_layers/questions/qf_2476_adjacent.png) |
| qf_3563 | [Repair and reverse](plots/adjacent_layers/questions/qf_3563_adjacent.png) |
| qg_1045 | [Repair and reverse](plots/adjacent_layers/questions/qg_1045_adjacent.png) |
| qg_1391 | [Repair and reverse](plots/adjacent_layers/questions/qg_1391_adjacent.png) |
| qg_1426 | [Repair and reverse](plots/adjacent_layers/questions/qg_1426_adjacent.png) |
| qg_1752 | [Repair and reverse](plots/adjacent_layers/questions/qg_1752_adjacent.png) |
| qg_2066 | [Repair and reverse](plots/adjacent_layers/questions/qg_2066_adjacent.png) |
| qg_2075 | [Repair and reverse](plots/adjacent_layers/questions/qg_2075_adjacent.png) |
| qg_2602 | [Repair and reverse](plots/adjacent_layers/questions/qg_2602_adjacent.png) |
| qg_2692 | [Repair and reverse](plots/adjacent_layers/questions/qg_2692_adjacent.png) |
| qg_4076 | [Repair and reverse](plots/adjacent_layers/questions/qg_4076_adjacent.png) |
| qg_4107 | [Repair and reverse](plots/adjacent_layers/questions/qg_4107_adjacent.png) |
| qg_4446 | [Repair and reverse](plots/adjacent_layers/questions/qg_4446_adjacent.png) |
| qg_886 | [Repair and reverse](plots/adjacent_layers/questions/qg_886_adjacent.png) |
| qw_10342 | [Repair and reverse](plots/adjacent_layers/questions/qw_10342_adjacent.png) |
| qw_10479 | [Repair and reverse](plots/adjacent_layers/questions/qw_10479_adjacent.png) |
| qw_1111 | [Repair and reverse](plots/adjacent_layers/questions/qw_1111_adjacent.png) |
| qw_11743 | [Repair and reverse](plots/adjacent_layers/questions/qw_11743_adjacent.png) |
| qw_12428 | [Repair and reverse](plots/adjacent_layers/questions/qw_12428_adjacent.png) |
| qw_12459 | [Repair and reverse](plots/adjacent_layers/questions/qw_12459_adjacent.png) |
| qw_1265 | [Repair and reverse](plots/adjacent_layers/questions/qw_1265_adjacent.png) |
| qw_12922 | [Repair and reverse](plots/adjacent_layers/questions/qw_12922_adjacent.png) |
| qw_13734 | [Repair and reverse](plots/adjacent_layers/questions/qw_13734_adjacent.png) |
| qw_13806 | [Repair and reverse](plots/adjacent_layers/questions/qw_13806_adjacent.png) |
| qw_13977 | [Repair and reverse](plots/adjacent_layers/questions/qw_13977_adjacent.png) |
| qw_14287 | [Repair and reverse](plots/adjacent_layers/questions/qw_14287_adjacent.png) |
| qw_2197 | [Repair and reverse](plots/adjacent_layers/questions/qw_2197_adjacent.png) |
| qw_2648 | [Repair and reverse](plots/adjacent_layers/questions/qw_2648_adjacent.png) |
| qw_3159 | [Repair and reverse](plots/adjacent_layers/questions/qw_3159_adjacent.png) |
| qw_3207 | [Repair and reverse](plots/adjacent_layers/questions/qw_3207_adjacent.png) |
| qw_4037 | [Repair and reverse](plots/adjacent_layers/questions/qw_4037_adjacent.png) |
| qw_4205 | [Repair and reverse](plots/adjacent_layers/questions/qw_4205_adjacent.png) |
| qw_5775 | [Repair and reverse](plots/adjacent_layers/questions/qw_5775_adjacent.png) |
| qw_601 | [Repair and reverse](plots/adjacent_layers/questions/qw_601_adjacent.png) |
| qw_605 | [Repair and reverse](plots/adjacent_layers/questions/qw_605_adjacent.png) |
| qw_6702 | [Repair and reverse](plots/adjacent_layers/questions/qw_6702_adjacent.png) |
| qw_7343 | [Repair and reverse](plots/adjacent_layers/questions/qw_7343_adjacent.png) |
| qw_751 | [Repair and reverse](plots/adjacent_layers/questions/qw_751_adjacent.png) |
| qw_7873 | [Repair and reverse](plots/adjacent_layers/questions/qw_7873_adjacent.png) |
| qw_7903 | [Repair and reverse](plots/adjacent_layers/questions/qw_7903_adjacent.png) |
| qw_8171 | [Repair and reverse](plots/adjacent_layers/questions/qw_8171_adjacent.png) |
| qw_8418 | [Repair and reverse](plots/adjacent_layers/questions/qw_8418_adjacent.png) |
| qw_8680 | [Repair and reverse](plots/adjacent_layers/questions/qw_8680_adjacent.png) |
| qw_9369 | [Repair and reverse](plots/adjacent_layers/questions/qw_9369_adjacent.png) |
| qw_9722 | [Repair and reverse](plots/adjacent_layers/questions/qw_9722_adjacent.png) |
| qw_9959 | [Repair and reverse](plots/adjacent_layers/questions/qw_9959_adjacent.png) |
| qz_1720 | [Repair and reverse](plots/adjacent_layers/questions/qz_1720_adjacent.png) |
| qz_204 | [Repair and reverse](plots/adjacent_layers/questions/qz_204_adjacent.png) |
| qz_256 | [Repair and reverse](plots/adjacent_layers/questions/qz_256_adjacent.png) |
| qz_418 | [Repair and reverse](plots/adjacent_layers/questions/qz_418_adjacent.png) |
| qz_5083 | [Repair and reverse](plots/adjacent_layers/questions/qz_5083_adjacent.png) |
| qz_5580 | [Repair and reverse](plots/adjacent_layers/questions/qz_5580_adjacent.png) |
| qz_5792 | [Repair and reverse](plots/adjacent_layers/questions/qz_5792_adjacent.png) |
| qz_6827 | [Repair and reverse](plots/adjacent_layers/questions/qz_6827_adjacent.png) |
| qz_690 | [Repair and reverse](plots/adjacent_layers/questions/qz_690_adjacent.png) |
| sfq_11011 | [Repair and reverse](plots/adjacent_layers/questions/sfq_11011_adjacent.png) |
| sfq_11106 | [Repair and reverse](plots/adjacent_layers/questions/sfq_11106_adjacent.png) |
| sfq_11368 | [Repair and reverse](plots/adjacent_layers/questions/sfq_11368_adjacent.png) |
| sfq_12262 | [Repair and reverse](plots/adjacent_layers/questions/sfq_12262_adjacent.png) |
| sfq_12907 | [Repair and reverse](plots/adjacent_layers/questions/sfq_12907_adjacent.png) |
| sfq_12930 | [Repair and reverse](plots/adjacent_layers/questions/sfq_12930_adjacent.png) |
| sfq_14024 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14024_adjacent.png) |
| sfq_14106 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14106_adjacent.png) |
| sfq_14108 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14108_adjacent.png) |
| sfq_14351 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14351_adjacent.png) |
| sfq_14462 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14462_adjacent.png) |
| sfq_15271 | [Repair and reverse](plots/adjacent_layers/questions/sfq_15271_adjacent.png) |
| sfq_15763 | [Repair and reverse](plots/adjacent_layers/questions/sfq_15763_adjacent.png) |
| sfq_15980 | [Repair and reverse](plots/adjacent_layers/questions/sfq_15980_adjacent.png) |
| sfq_16215 | [Repair and reverse](plots/adjacent_layers/questions/sfq_16215_adjacent.png) |
| sfq_18532 | [Repair and reverse](plots/adjacent_layers/questions/sfq_18532_adjacent.png) |
| sfq_189 | [Repair and reverse](plots/adjacent_layers/questions/sfq_189_adjacent.png) |
| sfq_19198 | [Repair and reverse](plots/adjacent_layers/questions/sfq_19198_adjacent.png) |
| sfq_19548 | [Repair and reverse](plots/adjacent_layers/questions/sfq_19548_adjacent.png) |
| sfq_22019 | [Repair and reverse](plots/adjacent_layers/questions/sfq_22019_adjacent.png) |
| sfq_22152 | [Repair and reverse](plots/adjacent_layers/questions/sfq_22152_adjacent.png) |
| sfq_22941 | [Repair and reverse](plots/adjacent_layers/questions/sfq_22941_adjacent.png) |
| sfq_23316 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23316_adjacent.png) |
| sfq_23511 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23511_adjacent.png) |
| sfq_23518 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23518_adjacent.png) |
| sfq_23699 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23699_adjacent.png) |
| sfq_24463 | [Repair and reverse](plots/adjacent_layers/questions/sfq_24463_adjacent.png) |
| sfq_24711 | [Repair and reverse](plots/adjacent_layers/questions/sfq_24711_adjacent.png) |
| sfq_2528 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2528_adjacent.png) |
| sfq_25402 | [Repair and reverse](plots/adjacent_layers/questions/sfq_25402_adjacent.png) |
| sfq_25575 | [Repair and reverse](plots/adjacent_layers/questions/sfq_25575_adjacent.png) |
| sfq_25785 | [Repair and reverse](plots/adjacent_layers/questions/sfq_25785_adjacent.png) |
| sfq_25793 | [Repair and reverse](plots/adjacent_layers/questions/sfq_25793_adjacent.png) |
| sfq_2746 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2746_adjacent.png) |
| sfq_2764 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2764_adjacent.png) |
| sfq_3345 | [Repair and reverse](plots/adjacent_layers/questions/sfq_3345_adjacent.png) |
| sfq_3708 | [Repair and reverse](plots/adjacent_layers/questions/sfq_3708_adjacent.png) |
| sfq_3721 | [Repair and reverse](plots/adjacent_layers/questions/sfq_3721_adjacent.png) |
| sfq_4245 | [Repair and reverse](plots/adjacent_layers/questions/sfq_4245_adjacent.png) |
| sfq_4319 | [Repair and reverse](plots/adjacent_layers/questions/sfq_4319_adjacent.png) |
| sfq_4394 | [Repair and reverse](plots/adjacent_layers/questions/sfq_4394_adjacent.png) |
| sfq_5173 | [Repair and reverse](plots/adjacent_layers/questions/sfq_5173_adjacent.png) |
| sfq_5799 | [Repair and reverse](plots/adjacent_layers/questions/sfq_5799_adjacent.png) |
| sfq_5918 | [Repair and reverse](plots/adjacent_layers/questions/sfq_5918_adjacent.png) |
| sfq_6116 | [Repair and reverse](plots/adjacent_layers/questions/sfq_6116_adjacent.png) |
| sfq_6767 | [Repair and reverse](plots/adjacent_layers/questions/sfq_6767_adjacent.png) |
| sfq_699 | [Repair and reverse](plots/adjacent_layers/questions/sfq_699_adjacent.png) |
| sfq_7766 | [Repair and reverse](plots/adjacent_layers/questions/sfq_7766_adjacent.png) |
| sfq_8308 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8308_adjacent.png) |
| sfq_8671 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8671_adjacent.png) |
| sfq_8710 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8710_adjacent.png) |
| sfq_873 | [Repair and reverse](plots/adjacent_layers/questions/sfq_873_adjacent.png) |
| sfq_8783 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8783_adjacent.png) |
| sfq_8867 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8867_adjacent.png) |
| tb_1385 | [Repair and reverse](plots/adjacent_layers/questions/tb_1385_adjacent.png) |
| tb_957 | [Repair and reverse](plots/adjacent_layers/questions/tb_957_adjacent.png) |
| tc_1181 | [Repair and reverse](plots/adjacent_layers/questions/tc_1181_adjacent.png) |
| tc_1858 | [Repair and reverse](plots/adjacent_layers/questions/tc_1858_adjacent.png) |
| tc_2317 | [Repair and reverse](plots/adjacent_layers/questions/tc_2317_adjacent.png) |
| tc_2849 | [Repair and reverse](plots/adjacent_layers/questions/tc_2849_adjacent.png) |
| tc_2930 | [Repair and reverse](plots/adjacent_layers/questions/tc_2930_adjacent.png) |
| tc_3119 | [Repair and reverse](plots/adjacent_layers/questions/tc_3119_adjacent.png) |
| tc_3155 | [Repair and reverse](plots/adjacent_layers/questions/tc_3155_adjacent.png) |
| tc_980 | [Repair and reverse](plots/adjacent_layers/questions/tc_980_adjacent.png) |
| wh_1957 | [Repair and reverse](plots/adjacent_layers/questions/wh_1957_adjacent.png) |
| wh_2442 | [Repair and reverse](plots/adjacent_layers/questions/wh_2442_adjacent.png) |
| wh_252 | [Repair and reverse](plots/adjacent_layers/questions/wh_252_adjacent.png) |
| wh_2594 | [Repair and reverse](plots/adjacent_layers/questions/wh_2594_adjacent.png) |
| wh_2928 | [Repair and reverse](plots/adjacent_layers/questions/wh_2928_adjacent.png) |
| wh_3688 | [Repair and reverse](plots/adjacent_layers/questions/wh_3688_adjacent.png) |
| wh_3810 | [Repair and reverse](plots/adjacent_layers/questions/wh_3810_adjacent.png) |
| wh_3956 | [Repair and reverse](plots/adjacent_layers/questions/wh_3956_adjacent.png) |
| wh_451 | [Repair and reverse](plots/adjacent_layers/questions/wh_451_adjacent.png) |
| wh_683 | [Repair and reverse](plots/adjacent_layers/questions/wh_683_adjacent.png) |
| wh_686 | [Repair and reverse](plots/adjacent_layers/questions/wh_686_adjacent.png) |
| wh_984 | [Repair and reverse](plots/adjacent_layers/questions/wh_984_adjacent.png) |

## Reproduction

Tables, review decisions, selected pair IDs, and concise settings are in `numerical/`. Full responses, activations, candidate curves and intervention checkpoints remain in the gitignored run folder.

```bash
uv run --no-sync python scripts/plot_expansion.py --answers runs/answer_eval_gemma3_1b_2000_20261022/full \
  --run runs/answer_eval_gemma3_1b_2000_20261022/mechanistic --out reference/answer_eval_gemma3_1b_2000_20261022 --stage all
```

The repository README documents the model experiment commands. Accuracy figures include SVG copies; all mechanistic figures are PNGs. File-hash manifests and validation logs stay in ignored `runs/`. Response identities in review files are retained so a review cannot silently apply to a changed answer. Regenerating this gallery requires the local run artifacts; the model rerun commands are in the repository README.
