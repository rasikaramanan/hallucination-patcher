# Top prompt flips (exploratory)

71 of 133 primary prompts flipped to the frozen correct first token under MATCHA at one or more layers.
These 10 examples are ranked by successful target-layer count, then maximum margin gain among successful layers, then item ID.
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

Full prompt text, original answers, token IDs, layers and control counts are in selected_prompts.csv/json.
Every saved trial for these examples, including all control donors and maps, is in selected_prompt_trials.csv.
