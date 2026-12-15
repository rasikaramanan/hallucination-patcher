# QA paraphrases and answer decisions

How can five paraphrases of the same trivia question produce different answers, and how does transferring a residual activation between those runs change the decision?

The original mechanistic study evaluates Qwen3.5-0.8B on 100 fixed TriviaQA question groups: the original question and five frozen paraphrases per group, for 600 prompts. It combines ordinary answer scoring, standard logit lens across all 24 blocks, correct/wrong candidate-token comparisons, and controlled activation patching. A later stage copies only a subset of residual channels, to test whether a small part of a layer is enough to change the answer. An expanded evaluation covers all 2,000 questions and 12,000 prompts on Qwen3.5-0.8B and, separately, on Gemma 3 1B IT. The released dataset is the starting input. No paraphrase-generation service or workflow is needed.

## What this project does

Each item is one TriviaQA question plus five frozen paraphrases (`lexical`, `syntactic`, `formal`, `conversational`, `reordered`). The model answers all six wordings with no document, using the instruction `Answer the trivia question with only the short answer. Do not explain.` Decoding is greedy. A response counts as correct when its normalized text matches the canonical answer or one of TriviaQA's aliases.

The mechanistic half asks whether that answer decision is carried by the residual stream. For a question that is correct under one wording and wrong under another, the patch copies the donor wording's residual vector into the target wording at the last prompt token, one layer at a time, then reads the next-token distribution. Four comparisons are reported:

| Condition | What is copied |
| --- | --- |
| Repair | Residual from a correct wording into a wrong wording of the same question |
| Reverse | Residual from a wrong wording into a correct wording of the same question |
| Self-patch | The target run's own residual (a no-op) |
| Unrelated donor | Residual from a different question that the model answered correctly |

A hit means the target candidate is the top next token. That is the first point where the two answers diverge, including after a shared prefix such as `Lake`. It is a token decision. Full greedy continuations are measured only for the Piano/trumpet example. The final layer is a direct donor-readout replacement and is left out of the rates below.

Two checkpoints are evaluated on the same 2,000 questions:

| Model | Layers | Residual width | Published run |
| --- | ---: | ---: | --- |
| Qwen3.5-0.8B, BF16 | 24 | 1,024 | MLX, 2026-10-21 |
| Gemma 3 1B IT, BF16 | 26 | 1,152 | CUDA, 2026-10-22 |

Layer indices are not aligned across the two architectures, and the eligible patch pairs were chosen separately. The accuracy comparison therefore uses the same 12,000 prompts; the patching comparison does not use the same pairs.


## Main results

On the same 12,000 wordings, Gemma answers more questions correctly than Qwen. Both models are sensitive to wording. For both models, a same-question residual donor moves the next-token decision in later layers, and a donor from a different question stays near the floor. Self-patching leaves the logits unchanged, so its token-flip rate is 0.

| | Qwen3.5-0.8B / MLX | Gemma 3 1B IT / CUDA |
| --- | ---: | ---: |
| Strict exact match | 12.125% (1,455/12,000) | 17.908% (2,149/12,000) |
| Mixed questions (some of six wordings correct) | 303/2,000 | 429/2,000 |
| Correctness flips among 10,000 original–paraphrase pairs | 625 | 941 |
| Normalized answer-string changes among those pairs | 6,092 | 6,254 |
| Eligible patch pairs (questions) | 1,206 (202) | 1,659 (263) |
| Repair rate, layers before the readout | 29.90% | 41.92% |
| Repair, different-question donor | 7.40% | 5.40% |
| Reverse rate, layers before the readout | 25.75% | 34.63% |
| Reverse, different-question donor | 6.17% | 3.55% |

The Gemma–Qwen accuracy difference on paired questions is **+5.78 percentage points**, with a 95% bootstrap interval of **+4.54 to +7.05**. Both the model and the backend differ. For Qwen alone, paraphrases score **+0.87 points** above the original wording (interval **+0.09 to +1.73**): the average shift is small, while 303 individual questions still change correctness. The layer-wise curves for both models are in [aggregate_rates_comparison.png](reference/answer_eval_gemma3_1b_2000_20261022/comparison/aggregate_rates_comparison.png). Depth on that figure is the patched layer divided by the model's layer count. The square at the right edge is the readout replacement.

Question-level Wilcoxon signed-rank tests compare the donor rate with self-patching at the layer of the largest aggregate margin jump (Qwen repair layer 23 and reverse layer 15; Gemma both layer 16). Each question contributes one rate. The alternative is that the donor rate is greater than 0, and questions tied at 0 are dropped.

| Contrast | Qwen (202 questions) | Gemma (263 questions) |
| --- | --- | --- |
| Repair vs self | median 1.00 vs 0, 199/202 above self, p < 1e-16 | median 0.80 vs 0, 243/263 above self, p < 1e-16 |
| Reverse vs self | median 0.20 vs 0, 117/202 above self, p < 1e-16 | median 0.50 vs 0, 224/263 above self, p < 1e-16 |

The same direction holds for the mean over all non-readout layers and for each question's own peak layer. Because self-patching is exactly 0, this test shows that the donor rate is not noise around zero. The sharper control is the different-question donor, which stays near the floor in the figure above.

Per-style accuracy, cohort splits, heatmaps, and the original 100-question counts are in the sections below and in the two dated galleries.

## Results to share

Start with [the results guide](reference/README.md). The [2,000-question results](reference/answer_eval_2000_20261021/README.md) contain figures, summary tables, and an [answer-level CSV](reference/answer_eval_2000_20261021/numerical/answers.csv) with all 12,000 outputs and scores. Send that dated folder for a results-only handoff; share the repository for code, frozen inputs, and rerun commands.

The separate [Gemma 3 1B results](reference/answer_eval_gemma3_1b_2000_20261022/README.md) repeat the evaluation on the same 2,000 questions and 12,000 wordings. Strict exact-match accuracy is **17.908% (2,149/12,000)**, compared with **12.125% (1,455/12,000)** for the saved Qwen run. The paired difference is **+5.78 percentage points**, with a 95% question-level bootstrap interval of **+4.54 to +7.05 points**. Gemma has 429 mixed-correctness groups versus Qwen's 303. See the [comparison figure](reference/answer_eval_gemma3_1b_2000_20261022/comparison/comparison.png) and [metric table](reference/answer_eval_gemma3_1b_2000_20261022/comparison/comparison.csv). This compares Gemma/CUDA with Qwen/MLX; both model and backend differ.

The completed Gemma mechanistic run contains **312,000 layer observations** and **258,804 interventions across 1,659 eligible pairs from 263 questions**. All 86,268 no-op interventions preserve the baseline logits exactly; endpoint and cache checks also pass. Across nonterminal layers, the question-balanced correct-token hit rate is 41.92% for repair versus 5.40% for unrelated donors; the wrong-token hit rate is 34.63% for reverse patching versus 3.55% for unrelated donors. These measure the selected divergent token, not full-answer correctness. See the [mechanistic summary](reference/answer_eval_gemma3_1b_2000_20261022/numerical/mechanistic_summary.json); layer 26 is excluded from these rates.

Published results retain concise experimental settings, seeds, pair selections, and review decisions. File-hash inventories and validation logs stay in gitignored `runs/`. Response-bound review identities remain because they prevent reusing a judgment for a changed answer. Seeds reproduce sampling and random choices; model/library versions and hardware can still affect generated answers.





## What changed: copying part of a layer instead of the whole layer

The original pipeline asks: *if we copy the entire residual vector from a correct paraphrase into a wrong one, at which transformer layer does the next-token decision move?* That is whole-layer patching: all **1,024** hidden numbers at one site.

The new stage asks a smaller question: *do we need all 1,024 numbers, or is a subset enough?* Same pairs, same last prompt token, same peak layers — but only `k` channels are copied.


## Selective-patching results (read this first)

These results are a **4-question slice**, not the full 100-question / 91-pair study. The four mixed items are Piano (`bb_6860`), Friedman (`dpql_608`), Lake Nicaragua (`jp_3598`), and Maxilla (`sfq_2764`). Together they give **27** correct/wrong paraphrase pairs. The pattern is clear on these items; other questions could need a different layer or a different `k`.

**k** is how many of the 1,024 residual numbers we copy from the correct run into the wrong run (`k = 1, 8, 32, 128, 512, 1024`). `k = 1024` is the original whole-layer patch.

For each pair we sort channels by **|donor − target|**: how different the correct run (**donor**) and the wrong run (**target**) are on that one coordinate. Absolute value means +3 and −3 count as equally large.

- **top_diff** — copy the k coordinates with the biggest differences.
- **bottom_diff** — copy the k coordinates where the two runs already look almost the same.
- **random** — copy k coordinates from a fixed shuffle (control).

If top_diff works and random/bottom do not at the same k, the ranking found a useful subset. If all three look the same, picking “the channels that differ” did not matter.

Repair means: start from a **wrong** paraphrase, copy channels from a **correct** paraphrase of the same question, then see whether the **correct next token** becomes the model’s top choice. That is a token decision (Piano vs trumpet), not a claim that the finished string is a fully correct answer.

| k copied | top_diff token flip | random | bottom_diff |
| ---: | ---: | ---: | ---: |
| 1 | ~3% | ~3% | 0% |
| 8 | ~9% | ~3% | ~1% |
| 32 | ~17% | ~2% | ~2% |
| 128 | ~45% | ~6% | 0% |
| 512 | ~78% | ~38% | ~2% |
| 1024 (whole layer) | ~90% | ~90% | ~90% |

**k = 512, 78% does not mean “78% of full answers became correct.”** It means: after copying the 512 largest-difference channels at the peak layers, the correct **next token** was the greedy winner on about 78% of those interventions (each question weighted equally). Copying the full layer at the same sites was about 90%. Random 512 was only ~38%; bottom 512 did almost nothing.

**Margin** is (logit of the correct token) − (logit of the wrong token). **Δmargin** is how much that gap moves after a patch. **Recovery** is Δmargin(k) / Δmargin(full layer):

- k=128 top_diff recovers ~**67%** of the whole-layer score movement.
- k=512 top_diff recovers ~**96%**.

The correct token can get much closer without becoming #1, so recovery can be high even when the flip rate is not. Copying a **single** high-difference channel almost never produces a large fix.

**Takeaway:** the paraphrase decision is not one magic neuron, and it is not uniformly smeared across all 1,024 channels either. On this slice, ranking by |donor − target| finds a **moderately large** useful subset (on the order of 100–500 coordinates, about 10–50% of the residual). You still need many of those top channels together.

Figures: `runs/qwen_selective/plots/selective/`.

## What the measurements mean

**Standard logit lens.** At the final prompt position, take the residual after each complete block and apply the model's existing final normalization and vocabulary projection. No intermediate decoder is trained. The projection remains BF16; probabilities use float32 log-softmax. Canonical first-token curves are proxies for multi-token answers. Single-token aliases are examined separately, including casing and leading-space forms; alternative forms are not summed into a complete-answer probability. Rank 1 includes tied maxima and need not identify the token selected by greedy tie-breaking.

Qwen3.5 has three Gated DeltaNet linear-attention blocks followed by one full-attention block, repeated six times. Capture uses prefix prefill followed by the final token, matching generation rather than changing the BF16 execution shape. Independent cached forwards must match the captured final logits, generated first token, and its generation log probability.

**Competing answers.** Correct and wrong candidates use the same activation and vocabulary distribution in each panel. When answers share a prefix, such as `Lake`, supply that identical prefix and compare the first differing tokens. Those measurements are explicitly conditional on the supplied prefix. Scores describe tokens, not probabilities of complete answers. Candidate phrases remain fixed across variants and layers.

**Activation patching.** A donor supplies one 1,024-dimensional residual vector. Replace the target's vector after one complete block, at the last context token, then finish the downstream computation. Each trial changes one layer and one position; patches do not accumulate across trials. Keep the target's own prefix attention and recurrent caches. No donor cache is substituted, and model weights never change.

| Condition | Target before patching | Donor |
| --- | --- | --- |
| `repair` | Incorrect answer | Correct paraphrase of the same question |
| `reverse` | Correct answer | Incorrect paraphrase of the same question |
| `noop_wrong` / `noop_correct` | Incorrect / correct answer | Its own unchanged vector |
| `unrelated_wrong` / `unrelated_correct` | Incorrect / correct answer | A different, correctly answered question |

The unrelated controls ask whether an irrelevant replacement can also help or disrupt an answer. Seed 42 selects one donor per pair from the five closest prompt lengths among source-unflagged, always-correct other questions with different canonical answers. The donor receives the same supplied answer prefix. This is a descriptive comparison with one donor, not a donor-population significance test. “Wrong” and “correct” in these labels describe the target before intervention.

No-op logits must remain exactly unchanged across the full vocabulary. Cache cloning is checked for mutation. Layer 24 directly replaces the donor readout: export it as an endpoint check, but exclude it from primary repair/reverse counts and adjacent-step rankings. For Piano/trumpet, continue greedily after a one-time patch for up to 24 additional tokens, using the resulting target cache. Continuation and intervention paths must agree.

The primary score is the final correct-token logit minus wrong-token logit. A larger margin does not mean the correct token wins: a third token may beat both. Token flips also do not establish complete-answer correctness. Full-answer changes are assessed for the Piano example only.

**Adjacent-layer changes.** For each fixed pair and condition, subtract the final margin after patching at layer L−1 from the final margin after patching at L. Then average within each question and equally across questions. These compare separate interventions; they are not natural layerwise contributions in an ordinary forward pass. Export 23→24 but rank only 1→2 through 22→23.

**Selective channel patching.** Same last-token site as whole-layer patching, but only `k` coordinates are replaced. See the results section above for the plain-language definitions of k, |donor − target|, recovery, and the 4-question numbers. Protocol details: nested `top_diff` / `bottom_diff` / seeded `random` subsets; empty mix must be a no-op; k=1024 must match the stored whole-layer margin; single-channel scans need not add to the k-channel effect; shared top-index lists are not identified neurons or weights.




