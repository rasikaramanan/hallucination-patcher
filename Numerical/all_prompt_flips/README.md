# Prompt flips (exploratory)

71 of 133 primary prompts flipped to the frozen correct first token under MATCHA at one or more layers.
These 71 examples are ranked by successful target-layer count, then maximum margin gain among successful layers, then item ID.
All 25 layers and the frozen donor controls are shown. Multiple wordings of one question can appear.

MATCHA mixes all 26 Gemma layers. The ridge panels show actual single-source Gemma → Ministral layer trials for these same prompts; they do not identify a single source for MATCHA.
Colors in the ridge panels indicate margin gain, and stars mark actual argmax flips. A positive margin against w alone does not guarantee c wins against every token.

These selected examples do not revise the registered full-population statistics and do not establish full-answer correctness.

| Rank | Prompt | Successful MATCHA layers | Largest margin gain among flips |
|---|---|---:|---:|
| 1 | bb_896__reordered | 20/25 | 7.438 |
| 2 | qb_7241__reordered | 17/25 | 2.125 |
| 3 | bb_4441__conversational | 17/25 | 1.625 |
| 4 | tc_2499__conversational | 16/25 | 10.750 |
| 5 | qb_260__formal | 16/25 | 1.188 |
| 6 | sfq_12907__syntactic | 15/25 | 2.812 |
| 7 | tc_2499__syntactic | 13/25 | 12.000 |
| 8 | odql_6719__conversational | 13/25 | 1.062 |
| 9 | tc_2499__original | 12/25 | 11.125 |
| 10 | dpql_1965__formal | 12/25 | 7.250 |
| 11 | tc_2849__formal | 11/25 | 4.188 |
| 12 | jp_3355__conversational | 11/25 | 3.375 |
| 13 | qb_8043__lexical | 11/25 | 1.062 |
| 14 | tc_2499__formal | 10/25 | 11.125 |
| 15 | sfq_5589__lexical | 10/25 | 3.375 |
| 16 | qb_7241__original | 10/25 | 1.625 |
| 17 | dpql_1965__original | 9/25 | 7.125 |
| 18 | qb_8014__conversational | 9/25 | 3.188 |
| 19 | odql_13__syntactic | 9/25 | 1.812 |
| 20 | bt_434__lexical | 9/25 | 0.125 |
| 21 | qw_1158__conversational | 8/25 | 3.438 |
| 22 | wh_4018__formal | 8/25 | 3.375 |
| 23 | bb_5314__original | 8/25 | 1.750 |
| 24 | odql_11421__original | 8/25 | 0.688 |
| 25 | qb_8014__syntactic | 7/25 | 3.500 |
| 26 | sfq_14380__original | 7/25 | 2.125 |
| 27 | odql_6719__original | 7/25 | 0.625 |
| 28 | qz_418__formal | 7/25 | 0.625 |
| 29 | dpql_4754__formal | 6/25 | 2.000 |
| 30 | qb_8660__lexical | 5/25 | 3.938 |
| 31 | wh_4018__syntactic | 5/25 | 2.250 |
| 32 | qz_418__reordered | 5/25 | 0.375 |
| 33 | sfq_14380__syntactic | 4/25 | 2.250 |
| 34 | sfq_3812__conversational | 4/25 | 1.875 |
| 35 | qw_6702__lexical | 4/25 | 1.750 |
| 36 | odql_13__lexical | 4/25 | 1.375 |
| 37 | sfq_11011__syntactic | 4/25 | 1.188 |
| 38 | odql_9858__reordered | 4/25 | 1.062 |
| 39 | bt_2287__reordered | 3/25 | 4.000 |
| 40 | qw_7873__original | 3/25 | 4.000 |
| 41 | qb_8014__lexical | 3/25 | 3.688 |
| 42 | qw_7873__lexical | 3/25 | 3.562 |
| 43 | sfq_8308__formal | 3/25 | 1.812 |
| 44 | wh_2928__syntactic | 3/25 | 1.500 |
| 45 | qw_10342__original | 3/25 | 0.875 |
| 46 | sfq_16215__conversational | 3/25 | 0.250 |
| 47 | qf_1239__lexical | 2/25 | 3.812 |
| 48 | bb_7189__syntactic | 2/25 | 3.250 |
| 49 | dpql_4754__conversational | 2/25 | 2.688 |
| 50 | wh_2928__original | 2/25 | 2.188 |
| 51 | bb_4519__conversational | 2/25 | 0.812 |
| 52 | bb_4441__original | 2/25 | 0.625 |
| 53 | sfq_16215__formal | 2/25 | 0.438 |
| 54 | qw_13977__lexical | 2/25 | 0.375 |
| 55 | jp_1473__original | 2/25 | 0.250 |
| 56 | dpql_5914__conversational | 2/25 | 0.188 |
| 57 | sfq_5589__syntactic | 2/25 | 0.125 |
| 58 | sfq_5589__reordered | 1/25 | 4.375 |
| 59 | sfq_5589__conversational | 1/25 | 4.125 |
| 60 | qw_7873__syntactic | 1/25 | 3.938 |
| 61 | sfq_9896__conversational | 1/25 | 1.875 |
| 62 | sfq_24463__formal | 1/25 | 1.812 |
| 63 | bb_7189__reordered | 1/25 | 1.562 |
| 64 | bb_8112__formal | 1/25 | 1.562 |
| 65 | qg_2602__syntactic | 1/25 | 1.250 |
| 66 | jp_722__formal | 1/25 | 1.000 |
| 67 | qf_1239__conversational | 1/25 | 1.000 |
| 68 | sfq_7766__formal | 1/25 | 0.938 |
| 69 | odql_3793__reordered | 1/25 | 0.250 |
| 70 | qb_2935__reordered | 1/25 | 0.250 |
| 71 | sfq_16215__original | 1/25 | 0.188 |

Full prompt text, original answers, token IDs, layers and control counts are in selected_prompts.csv/json.
Every saved trial for these examples, including all control donors and maps, is in selected_prompt_trials.csv.

All 71 selected prompts are included across 8 pages. Open index.html to browse.
Ridge colors use the same scale on every page. Full overview: all_matcha_successful_layers.png/svg.
