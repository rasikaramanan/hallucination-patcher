# 2,000-question evaluation — 2026-10-21

Qwen3.5-0.8B, original BF16 checkpoint; 12,000 prompts. These results belong to the expanded run. The original 100-question figures remain in `../plots/`.

**Scoring:** normalized exact match against canonical answers and supplied aliases. These are not the original study’s reviewed accuracy labels. Answer-string changes do not necessarily indicate semantic disagreement.

Overall accuracy: **12.125%**. Mixed correctness: **303/2000**. Correctness flips: **625/10,000**; normalized answer changes: **6,092/10,000**.

Layer capture covers **12,000 prompts × 24 layers**. Patching covers **1,206 eligible pairs from 202 questions**, with **173,664 interventions**.

Patching uses EM-defined groups with a separate assistant eligibility review. Source-flagged groups, ambiguous answer/alias cases, non-direct answers, truncated outputs, and unsupported EOS divergences are excluded. Donors come from always-EM-correct, source-unflagged groups and must match their canonical answer. Seed 42 selects among five nearest prompt lengths. This is a conservative extension, not an exact replication of the original reviewed pair selection.

Layer 24 is a direct donor-readout replacement and is excluded from peak searches. Aggregate rates weight questions equally; per-question panels average that question’s pairs. Patch success means the selected divergent token wins, not that the complete answer becomes correct; full continuations are measured only for the Piano/trumpet case. Logit-lens curves are descriptive token readouts, not causal localization or full-answer probabilities.

Heatmaps are paginated in sorted question-ID order, 40 questions per page. Every eligible question also has an individual adjacent-layer figure.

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
| patching | [piano full answers](plots/patching/piano_full_answers.png) |
| sensitivity | [answer consistency](plots/sensitivity/answer_consistency.png) |
| sensitivity | [correctness transitions](plots/sensitivity/correctness_transitions.png) |
| sensitivity | [correctness vs diversity](plots/sensitivity/correctness_vs_diversity.png) |

## Individual questions

| Question ID | Adjacent-layer plot |
| --- | --- |
| bb_1172 | [Repair and reverse](plots/adjacent_layers/questions/bb_1172_adjacent.png) |
| bb_1372 | [Repair and reverse](plots/adjacent_layers/questions/bb_1372_adjacent.png) |
| bb_1666 | [Repair and reverse](plots/adjacent_layers/questions/bb_1666_adjacent.png) |
| bb_2266 | [Repair and reverse](plots/adjacent_layers/questions/bb_2266_adjacent.png) |
| bb_3041 | [Repair and reverse](plots/adjacent_layers/questions/bb_3041_adjacent.png) |
| bb_3277 | [Repair and reverse](plots/adjacent_layers/questions/bb_3277_adjacent.png) |
| bb_3702 | [Repair and reverse](plots/adjacent_layers/questions/bb_3702_adjacent.png) |
| bb_3706 | [Repair and reverse](plots/adjacent_layers/questions/bb_3706_adjacent.png) |
| bb_3795 | [Repair and reverse](plots/adjacent_layers/questions/bb_3795_adjacent.png) |
| bb_4180 | [Repair and reverse](plots/adjacent_layers/questions/bb_4180_adjacent.png) |
| bb_4745 | [Repair and reverse](plots/adjacent_layers/questions/bb_4745_adjacent.png) |
| bb_4887 | [Repair and reverse](plots/adjacent_layers/questions/bb_4887_adjacent.png) |
| bb_5317 | [Repair and reverse](plots/adjacent_layers/questions/bb_5317_adjacent.png) |
| bb_5577 | [Repair and reverse](plots/adjacent_layers/questions/bb_5577_adjacent.png) |
| bb_5981 | [Repair and reverse](plots/adjacent_layers/questions/bb_5981_adjacent.png) |
| bb_6723 | [Repair and reverse](plots/adjacent_layers/questions/bb_6723_adjacent.png) |
| bb_6849 | [Repair and reverse](plots/adjacent_layers/questions/bb_6849_adjacent.png) |
| bb_6860 | [Repair and reverse](plots/adjacent_layers/questions/bb_6860_adjacent.png) |
| bb_7189 | [Repair and reverse](plots/adjacent_layers/questions/bb_7189_adjacent.png) |
| bb_7262 | [Repair and reverse](plots/adjacent_layers/questions/bb_7262_adjacent.png) |
| bb_7429 | [Repair and reverse](plots/adjacent_layers/questions/bb_7429_adjacent.png) |
| bb_7700 | [Repair and reverse](plots/adjacent_layers/questions/bb_7700_adjacent.png) |
| bb_7968 | [Repair and reverse](plots/adjacent_layers/questions/bb_7968_adjacent.png) |
| bb_8041 | [Repair and reverse](plots/adjacent_layers/questions/bb_8041_adjacent.png) |
| bb_8112 | [Repair and reverse](plots/adjacent_layers/questions/bb_8112_adjacent.png) |
| bb_862 | [Repair and reverse](plots/adjacent_layers/questions/bb_862_adjacent.png) |
| bb_9001 | [Repair and reverse](plots/adjacent_layers/questions/bb_9001_adjacent.png) |
| bt_1268 | [Repair and reverse](plots/adjacent_layers/questions/bt_1268_adjacent.png) |
| bt_2066 | [Repair and reverse](plots/adjacent_layers/questions/bt_2066_adjacent.png) |
| bt_2598 | [Repair and reverse](plots/adjacent_layers/questions/bt_2598_adjacent.png) |
| bt_264 | [Repair and reverse](plots/adjacent_layers/questions/bt_264_adjacent.png) |
| bt_2651 | [Repair and reverse](plots/adjacent_layers/questions/bt_2651_adjacent.png) |
| bt_3512 | [Repair and reverse](plots/adjacent_layers/questions/bt_3512_adjacent.png) |
| bt_3655 | [Repair and reverse](plots/adjacent_layers/questions/bt_3655_adjacent.png) |
| bt_4413 | [Repair and reverse](plots/adjacent_layers/questions/bt_4413_adjacent.png) |
| bt_85 | [Repair and reverse](plots/adjacent_layers/questions/bt_85_adjacent.png) |
| dpql_1068 | [Repair and reverse](plots/adjacent_layers/questions/dpql_1068_adjacent.png) |
| dpql_1280 | [Repair and reverse](plots/adjacent_layers/questions/dpql_1280_adjacent.png) |
| dpql_1965 | [Repair and reverse](plots/adjacent_layers/questions/dpql_1965_adjacent.png) |
| dpql_2572 | [Repair and reverse](plots/adjacent_layers/questions/dpql_2572_adjacent.png) |
| dpql_3790 | [Repair and reverse](plots/adjacent_layers/questions/dpql_3790_adjacent.png) |
| dpql_4590 | [Repair and reverse](plots/adjacent_layers/questions/dpql_4590_adjacent.png) |
| dpql_5011 | [Repair and reverse](plots/adjacent_layers/questions/dpql_5011_adjacent.png) |
| dpql_608 | [Repair and reverse](plots/adjacent_layers/questions/dpql_608_adjacent.png) |
| dpql_6139 | [Repair and reverse](plots/adjacent_layers/questions/dpql_6139_adjacent.png) |
| jp_1473 | [Repair and reverse](plots/adjacent_layers/questions/jp_1473_adjacent.png) |
| jp_1647 | [Repair and reverse](plots/adjacent_layers/questions/jp_1647_adjacent.png) |
| jp_184 | [Repair and reverse](plots/adjacent_layers/questions/jp_184_adjacent.png) |
| jp_1890 | [Repair and reverse](plots/adjacent_layers/questions/jp_1890_adjacent.png) |
| jp_1936 | [Repair and reverse](plots/adjacent_layers/questions/jp_1936_adjacent.png) |
| jp_2004 | [Repair and reverse](plots/adjacent_layers/questions/jp_2004_adjacent.png) |
| jp_2011 | [Repair and reverse](plots/adjacent_layers/questions/jp_2011_adjacent.png) |
| jp_2518 | [Repair and reverse](plots/adjacent_layers/questions/jp_2518_adjacent.png) |
| jp_2571 | [Repair and reverse](plots/adjacent_layers/questions/jp_2571_adjacent.png) |
| jp_3355 | [Repair and reverse](plots/adjacent_layers/questions/jp_3355_adjacent.png) |
| jp_3569 | [Repair and reverse](plots/adjacent_layers/questions/jp_3569_adjacent.png) |
| jp_3580 | [Repair and reverse](plots/adjacent_layers/questions/jp_3580_adjacent.png) |
| jp_3598 | [Repair and reverse](plots/adjacent_layers/questions/jp_3598_adjacent.png) |
| jp_980 | [Repair and reverse](plots/adjacent_layers/questions/jp_980_adjacent.png) |
| odql_10432 | [Repair and reverse](plots/adjacent_layers/questions/odql_10432_adjacent.png) |
| odql_10808 | [Repair and reverse](plots/adjacent_layers/questions/odql_10808_adjacent.png) |
| odql_11066 | [Repair and reverse](plots/adjacent_layers/questions/odql_11066_adjacent.png) |
| odql_11421 | [Repair and reverse](plots/adjacent_layers/questions/odql_11421_adjacent.png) |
| odql_11516 | [Repair and reverse](plots/adjacent_layers/questions/odql_11516_adjacent.png) |
| odql_11589 | [Repair and reverse](plots/adjacent_layers/questions/odql_11589_adjacent.png) |
| odql_11948 | [Repair and reverse](plots/adjacent_layers/questions/odql_11948_adjacent.png) |
| odql_12059 | [Repair and reverse](plots/adjacent_layers/questions/odql_12059_adjacent.png) |
| odql_12133 | [Repair and reverse](plots/adjacent_layers/questions/odql_12133_adjacent.png) |
| odql_12328 | [Repair and reverse](plots/adjacent_layers/questions/odql_12328_adjacent.png) |
| odql_13834 | [Repair and reverse](plots/adjacent_layers/questions/odql_13834_adjacent.png) |
| odql_2653 | [Repair and reverse](plots/adjacent_layers/questions/odql_2653_adjacent.png) |
| odql_4032 | [Repair and reverse](plots/adjacent_layers/questions/odql_4032_adjacent.png) |
| odql_4943 | [Repair and reverse](plots/adjacent_layers/questions/odql_4943_adjacent.png) |
| odql_547 | [Repair and reverse](plots/adjacent_layers/questions/odql_547_adjacent.png) |
| odql_6029 | [Repair and reverse](plots/adjacent_layers/questions/odql_6029_adjacent.png) |
| odql_6295 | [Repair and reverse](plots/adjacent_layers/questions/odql_6295_adjacent.png) |
| odql_6719 | [Repair and reverse](plots/adjacent_layers/questions/odql_6719_adjacent.png) |
| odql_7016 | [Repair and reverse](plots/adjacent_layers/questions/odql_7016_adjacent.png) |
| odql_897 | [Repair and reverse](plots/adjacent_layers/questions/odql_897_adjacent.png) |
| odql_9086 | [Repair and reverse](plots/adjacent_layers/questions/odql_9086_adjacent.png) |
| odql_952 | [Repair and reverse](plots/adjacent_layers/questions/odql_952_adjacent.png) |
| odql_9667 | [Repair and reverse](plots/adjacent_layers/questions/odql_9667_adjacent.png) |
| odql_9858 | [Repair and reverse](plots/adjacent_layers/questions/odql_9858_adjacent.png) |
| qb_10036 | [Repair and reverse](plots/adjacent_layers/questions/qb_10036_adjacent.png) |
| qb_1010 | [Repair and reverse](plots/adjacent_layers/questions/qb_1010_adjacent.png) |
| qb_10328 | [Repair and reverse](plots/adjacent_layers/questions/qb_10328_adjacent.png) |
| qb_1340 | [Repair and reverse](plots/adjacent_layers/questions/qb_1340_adjacent.png) |
| qb_2215 | [Repair and reverse](plots/adjacent_layers/questions/qb_2215_adjacent.png) |
| qb_2712 | [Repair and reverse](plots/adjacent_layers/questions/qb_2712_adjacent.png) |
| qb_2854 | [Repair and reverse](plots/adjacent_layers/questions/qb_2854_adjacent.png) |
| qb_3830 | [Repair and reverse](plots/adjacent_layers/questions/qb_3830_adjacent.png) |
| qb_4246 | [Repair and reverse](plots/adjacent_layers/questions/qb_4246_adjacent.png) |
| qb_4849 | [Repair and reverse](plots/adjacent_layers/questions/qb_4849_adjacent.png) |
| qb_5182 | [Repair and reverse](plots/adjacent_layers/questions/qb_5182_adjacent.png) |
| qb_5694 | [Repair and reverse](plots/adjacent_layers/questions/qb_5694_adjacent.png) |
| qb_6853 | [Repair and reverse](plots/adjacent_layers/questions/qb_6853_adjacent.png) |
| qb_7241 | [Repair and reverse](plots/adjacent_layers/questions/qb_7241_adjacent.png) |
| qb_7436 | [Repair and reverse](plots/adjacent_layers/questions/qb_7436_adjacent.png) |
| qb_7761 | [Repair and reverse](plots/adjacent_layers/questions/qb_7761_adjacent.png) |
| qb_941 | [Repair and reverse](plots/adjacent_layers/questions/qb_941_adjacent.png) |
| qb_9568 | [Repair and reverse](plots/adjacent_layers/questions/qb_9568_adjacent.png) |
| qf_1239 | [Repair and reverse](plots/adjacent_layers/questions/qf_1239_adjacent.png) |
| qf_1441 | [Repair and reverse](plots/adjacent_layers/questions/qf_1441_adjacent.png) |
| qf_1667 | [Repair and reverse](plots/adjacent_layers/questions/qf_1667_adjacent.png) |
| qf_2476 | [Repair and reverse](plots/adjacent_layers/questions/qf_2476_adjacent.png) |
| qf_3699 | [Repair and reverse](plots/adjacent_layers/questions/qf_3699_adjacent.png) |
| qf_475 | [Repair and reverse](plots/adjacent_layers/questions/qf_475_adjacent.png) |
| qg_1045 | [Repair and reverse](plots/adjacent_layers/questions/qg_1045_adjacent.png) |
| qg_1127 | [Repair and reverse](plots/adjacent_layers/questions/qg_1127_adjacent.png) |
| qg_1218 | [Repair and reverse](plots/adjacent_layers/questions/qg_1218_adjacent.png) |
| qg_1340 | [Repair and reverse](plots/adjacent_layers/questions/qg_1340_adjacent.png) |
| qg_1358 | [Repair and reverse](plots/adjacent_layers/questions/qg_1358_adjacent.png) |
| qg_1391 | [Repair and reverse](plots/adjacent_layers/questions/qg_1391_adjacent.png) |
| qg_2063 | [Repair and reverse](plots/adjacent_layers/questions/qg_2063_adjacent.png) |
| qg_2166 | [Repair and reverse](plots/adjacent_layers/questions/qg_2166_adjacent.png) |
| qg_3679 | [Repair and reverse](plots/adjacent_layers/questions/qg_3679_adjacent.png) |
| qg_4165 | [Repair and reverse](plots/adjacent_layers/questions/qg_4165_adjacent.png) |
| qw_1111 | [Repair and reverse](plots/adjacent_layers/questions/qw_1111_adjacent.png) |
| qw_113 | [Repair and reverse](plots/adjacent_layers/questions/qw_113_adjacent.png) |
| qw_11620 | [Repair and reverse](plots/adjacent_layers/questions/qw_11620_adjacent.png) |
| qw_1223 | [Repair and reverse](plots/adjacent_layers/questions/qw_1223_adjacent.png) |
| qw_12922 | [Repair and reverse](plots/adjacent_layers/questions/qw_12922_adjacent.png) |
| qw_13734 | [Repair and reverse](plots/adjacent_layers/questions/qw_13734_adjacent.png) |
| qw_1393 | [Repair and reverse](plots/adjacent_layers/questions/qw_1393_adjacent.png) |
| qw_14053 | [Repair and reverse](plots/adjacent_layers/questions/qw_14053_adjacent.png) |
| qw_14287 | [Repair and reverse](plots/adjacent_layers/questions/qw_14287_adjacent.png) |
| qw_145 | [Repair and reverse](plots/adjacent_layers/questions/qw_145_adjacent.png) |
| qw_14883 | [Repair and reverse](plots/adjacent_layers/questions/qw_14883_adjacent.png) |
| qw_15572 | [Repair and reverse](plots/adjacent_layers/questions/qw_15572_adjacent.png) |
| qw_1967 | [Repair and reverse](plots/adjacent_layers/questions/qw_1967_adjacent.png) |
| qw_2197 | [Repair and reverse](plots/adjacent_layers/questions/qw_2197_adjacent.png) |
| qw_3207 | [Repair and reverse](plots/adjacent_layers/questions/qw_3207_adjacent.png) |
| qw_3348 | [Repair and reverse](plots/adjacent_layers/questions/qw_3348_adjacent.png) |
| qw_5351 | [Repair and reverse](plots/adjacent_layers/questions/qw_5351_adjacent.png) |
| qw_5549 | [Repair and reverse](plots/adjacent_layers/questions/qw_5549_adjacent.png) |
| qw_605 | [Repair and reverse](plots/adjacent_layers/questions/qw_605_adjacent.png) |
| qw_6702 | [Repair and reverse](plots/adjacent_layers/questions/qw_6702_adjacent.png) |
| qw_7873 | [Repair and reverse](plots/adjacent_layers/questions/qw_7873_adjacent.png) |
| qw_8418 | [Repair and reverse](plots/adjacent_layers/questions/qw_8418_adjacent.png) |
| qw_8715 | [Repair and reverse](plots/adjacent_layers/questions/qw_8715_adjacent.png) |
| qw_9722 | [Repair and reverse](plots/adjacent_layers/questions/qw_9722_adjacent.png) |
| qw_9959 | [Repair and reverse](plots/adjacent_layers/questions/qw_9959_adjacent.png) |
| qz_1958 | [Repair and reverse](plots/adjacent_layers/questions/qz_1958_adjacent.png) |
| qz_204 | [Repair and reverse](plots/adjacent_layers/questions/qz_204_adjacent.png) |
| qz_2508 | [Repair and reverse](plots/adjacent_layers/questions/qz_2508_adjacent.png) |
| qz_256 | [Repair and reverse](plots/adjacent_layers/questions/qz_256_adjacent.png) |
| qz_3130 | [Repair and reverse](plots/adjacent_layers/questions/qz_3130_adjacent.png) |
| qz_6391 | [Repair and reverse](plots/adjacent_layers/questions/qz_6391_adjacent.png) |
| qz_68 | [Repair and reverse](plots/adjacent_layers/questions/qz_68_adjacent.png) |
| sfq_12824 | [Repair and reverse](plots/adjacent_layers/questions/sfq_12824_adjacent.png) |
| sfq_12907 | [Repair and reverse](plots/adjacent_layers/questions/sfq_12907_adjacent.png) |
| sfq_14108 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14108_adjacent.png) |
| sfq_14380 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14380_adjacent.png) |
| sfq_14641 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14641_adjacent.png) |
| sfq_14796 | [Repair and reverse](plots/adjacent_layers/questions/sfq_14796_adjacent.png) |
| sfq_15249 | [Repair and reverse](plots/adjacent_layers/questions/sfq_15249_adjacent.png) |
| sfq_15376 | [Repair and reverse](plots/adjacent_layers/questions/sfq_15376_adjacent.png) |
| sfq_17762 | [Repair and reverse](plots/adjacent_layers/questions/sfq_17762_adjacent.png) |
| sfq_18876 | [Repair and reverse](plots/adjacent_layers/questions/sfq_18876_adjacent.png) |
| sfq_19548 | [Repair and reverse](plots/adjacent_layers/questions/sfq_19548_adjacent.png) |
| sfq_196 | [Repair and reverse](plots/adjacent_layers/questions/sfq_196_adjacent.png) |
| sfq_2184 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2184_adjacent.png) |
| sfq_22055 | [Repair and reverse](plots/adjacent_layers/questions/sfq_22055_adjacent.png) |
| sfq_2213 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2213_adjacent.png) |
| sfq_22962 | [Repair and reverse](plots/adjacent_layers/questions/sfq_22962_adjacent.png) |
| sfq_23699 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23699_adjacent.png) |
| sfq_23703 | [Repair and reverse](plots/adjacent_layers/questions/sfq_23703_adjacent.png) |
| sfq_24346 | [Repair and reverse](plots/adjacent_layers/questions/sfq_24346_adjacent.png) |
| sfq_24463 | [Repair and reverse](plots/adjacent_layers/questions/sfq_24463_adjacent.png) |
| sfq_24711 | [Repair and reverse](plots/adjacent_layers/questions/sfq_24711_adjacent.png) |
| sfq_2520 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2520_adjacent.png) |
| sfq_2718 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2718_adjacent.png) |
| sfq_2764 | [Repair and reverse](plots/adjacent_layers/questions/sfq_2764_adjacent.png) |
| sfq_3721 | [Repair and reverse](plots/adjacent_layers/questions/sfq_3721_adjacent.png) |
| sfq_4264 | [Repair and reverse](plots/adjacent_layers/questions/sfq_4264_adjacent.png) |
| sfq_4870 | [Repair and reverse](plots/adjacent_layers/questions/sfq_4870_adjacent.png) |
| sfq_5589 | [Repair and reverse](plots/adjacent_layers/questions/sfq_5589_adjacent.png) |
| sfq_6987 | [Repair and reverse](plots/adjacent_layers/questions/sfq_6987_adjacent.png) |
| sfq_7766 | [Repair and reverse](plots/adjacent_layers/questions/sfq_7766_adjacent.png) |
| sfq_829 | [Repair and reverse](plots/adjacent_layers/questions/sfq_829_adjacent.png) |
| sfq_8482 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8482_adjacent.png) |
| sfq_8710 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8710_adjacent.png) |
| sfq_893 | [Repair and reverse](plots/adjacent_layers/questions/sfq_893_adjacent.png) |
| sfq_8956 | [Repair and reverse](plots/adjacent_layers/questions/sfq_8956_adjacent.png) |
| sfq_9896 | [Repair and reverse](plots/adjacent_layers/questions/sfq_9896_adjacent.png) |
| tb_1935 | [Repair and reverse](plots/adjacent_layers/questions/tb_1935_adjacent.png) |
| tb_957 | [Repair and reverse](plots/adjacent_layers/questions/tb_957_adjacent.png) |
| tc_1365 | [Repair and reverse](plots/adjacent_layers/questions/tc_1365_adjacent.png) |
| tc_2252 | [Repair and reverse](plots/adjacent_layers/questions/tc_2252_adjacent.png) |
| tc_2257 | [Repair and reverse](plots/adjacent_layers/questions/tc_2257_adjacent.png) |
| tc_2317 | [Repair and reverse](plots/adjacent_layers/questions/tc_2317_adjacent.png) |
| tc_2499 | [Repair and reverse](plots/adjacent_layers/questions/tc_2499_adjacent.png) |
| tc_2849 | [Repair and reverse](plots/adjacent_layers/questions/tc_2849_adjacent.png) |
| tc_955 | [Repair and reverse](plots/adjacent_layers/questions/tc_955_adjacent.png) |
| wh_1106 | [Repair and reverse](plots/adjacent_layers/questions/wh_1106_adjacent.png) |
| wh_3204 | [Repair and reverse](plots/adjacent_layers/questions/wh_3204_adjacent.png) |
| wh_3688 | [Repair and reverse](plots/adjacent_layers/questions/wh_3688_adjacent.png) |
| wh_3741 | [Repair and reverse](plots/adjacent_layers/questions/wh_3741_adjacent.png) |
| wh_3956 | [Repair and reverse](plots/adjacent_layers/questions/wh_3956_adjacent.png) |
| wh_4010 | [Repair and reverse](plots/adjacent_layers/questions/wh_4010_adjacent.png) |
| wh_522 | [Repair and reverse](plots/adjacent_layers/questions/wh_522_adjacent.png) |
| wh_845 | [Repair and reverse](plots/adjacent_layers/questions/wh_845_adjacent.png) |

## Reproduction

Tables, review decisions, selected pair IDs, and concise settings are in `numerical/`. Full responses, activations, candidate curves and intervention checkpoints remain in the gitignored run folder.

```bash
uv run --no-sync python scripts/plot_expansion.py --answers runs/answer_eval_2000_20261021/full \
  --run runs/answer_eval_2000_20261021/mechanistic --out reference/answer_eval_2000_20261021 --stage all
```

The repository README documents the model experiment commands. Accuracy figures include SVG copies; all mechanistic figures are PNGs. File-hash manifests and validation logs stay in ignored `runs/`. Response identities in review files are retained so a review cannot silently apply to a changed answer. Regenerating this gallery requires the local run artifacts; the model rerun commands are in the repository README.
