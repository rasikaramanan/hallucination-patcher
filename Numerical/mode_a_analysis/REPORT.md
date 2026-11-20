# Mode A: first-token activation replacement

Completed run: 133 repair prompts / 77 questions; 500 both-correct prompts / 275 questions.
All 5,064 map-target records and 100,190 trials passed the frozen integrity verifier.

## Confirmatory MATCHA result

Each question has equal weight. Prompt items and layers 1–25 are averaged within question.
Intervals are nominal 95% percentile question-bootstrap intervals (2,000 draws, seed 42).

| Paired contrast | Difference (percentage points) | 95% CI |
|---|---:|---:|
| gemma_right - gemma_wrong | 0.71 | [-0.53, 2.01] |
| gemma_right - shuffled | 0.92 | [-0.93, 2.94] |

## Layer averages

| Map | Correct donor hit rate | Both-correct token survival |
|---|---:|---:|
| matcha | 13.13% | 83.40% |
| same_layer | 12.81% | 86.28% |

## Interpretation limits

- These are first-token hits against the frozen target token, not full-answer exact match.
- Best layers and ridge cells are descriptive; no layer was selected for the confirmatory result.
- Per-layer bands are nominal pointwise intervals, without familywise correction.
- The within-Ministral reference uses a different cohort and is contextual, not an upper bound.
- Native self replacement leaves logits exactly unchanged. Maps and normalization were fitted on LIMA only.
- A surviving alternative token is not scored as a repair unless it equals the frozen correct token c.
- Post-collection analysis code implements the already committed statistical design; it does not change it.
- Norm ratios use each repair prompt’s freshly captured native self-state norm. No-op norm ratios are undefined in the saved record and remain blank.

Detailed outputs: analysis.json, per_layer.csv, contrasts.csv, layer_averages.csv, question_means.csv, and figures/*.png / *.svg.
