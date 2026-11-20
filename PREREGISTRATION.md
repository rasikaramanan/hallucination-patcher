# LIMA alignment and TriviaQA cross-model patching

This is the pre-collection protocol for the CrossModel Study. The machine-readable contract
is `Numerical/design.json`; exact target prompts, tokens, donor assignments, no-op prompts,
and collection keys are in `Numerical/eval_items.json`. This registration takes effect when
these files and their bound LIMA provenance are committed. No activation dataset, map fit,
or stitching result has been collected at registration.

## Question and scope

Can a Gemma 3 1B IT state, translated by a LIMA-trained map, repair Ministral 3 3B's wrong
first answer token on the identical TriviaQA prompt? Both models and all GPU stages use
the NVIDIA RTX 4000 Ada Generation, pinned model revisions and software, BF16 model
execution, eager attention, deterministic CUDA, TF32 disabled, and seed 42.

Only Mode A, full replacement, is in the main experiment. Mode B difference transfer is
deferred. The intervention replaces the final prompt token's state at one decoder-block
output, before the final norm. All 26 source-layer states feed MATCHA; target layers 1–25
are patched independently. Generated positions are never aligned across tokenizers.

## Data and fixed selection

LIMA is pinned to `68958e98267f5fb4a52a03ebcdae4ae59213fa7c`. Use the first user turn of
each conversation, unchanged, with the existing system instruction and each model's chat
template. The original 1,030 training records were shuffled with `random.Random(42)`;
the first 103 are validation and the remainder training. Exclude only training record 547,
which duplicates official test record 83; do not reshuffle or backfill. Final split:
**926 training / 103 validation / 300 official test**. The LIMA cap is 2,048 tokens and
TriviaQA remains at 1,024, with no truncation. All audited LIMA prompts fit.

The split ratio/seed and extraction convention are this study's explicit choices, not
claims of exact reproduction of unspecified MATCHA preprocessing. Normalized exact-text
overlap screening found no remaining LIMA duplicates or overlap with the 12,000 TriviaQA
wordings; this is not a guarantee against semantic overlap. Preserve original dataset
files and the license notices in `licenses/`.

Gemma's new 12,000-prompt greedy run on the study GPU yielded 2,162 strict matches and
zero first-token raw-logit argmax mismatches. Reuse the frozen Ministral baseline (4,093
strict matches). Greedy code/input hashes, all saved Gemma records, and both models'
scores have been independently verified. Neither greedy answer generation nor this
tokenizer-only preparation is activation-dataset collection.

Apply the frozen A/B/C quality rules to the same-prompt correct/wrong contrast. Require
distinct non-stop correct/wrong first tokens in Ministral vocabulary. The frozen populations are:

| Population | Prompts | Questions | Target correct token |
|---|---:|---:|---|
| Primary | 133 | 77 | Ministral's own correct first token from an eligible other wording |
| Optional secondary | 234 | 115 | First token of Gemma's correct answer text encoded with Ministral's tokenizer |
| Separate both-right no-op | 500 | 275 | Ministral's own correct first token on that prompt |

Choose a single eligible correct wording in fixed style order, rather than multiplying an
item by the number of correct wordings. Each evaluation prompt has a Gemma-wrong donor
(same question if eligible, otherwise a both-wrong other-question donor) and a shuffled
Gemma-right donor from another evaluation question. Selection uses only frozen questions,
answers, flags, and seed 42. Donor keys and fallback status are recorded. The primary and
secondary populations overlap and are not independent validation/evaluation sets.

## Maps and controls

Fit normalization and maps exclusively on LIMA training states. Select map checkpoints,
learning settings, and ridge penalties using LIMA validation only; evaluate the frozen
selection on the 300 LIMA test prompts. Never use TriviaQA repair results to choose maps.

MATCHA uses learned target-layer queries, input-dependent source keys, softmax source-layer
mixing, a shared 1,152-to-3,072 projection, and a residual Linear–GELU–Linear FF with width
512. The agreed sweep is temperature {1, 4} and learning rate {0.001, 0.0003}. Implementation
settings are specified before results in `Scripts/study_design.py` and copied into
`Numerical/design.json`: 1,152-dimensional keys, float32 map training, batch size 32,
AdamW with weight decay 0, at most 60 epochs, 10% warmup plus cosine schedule, and patience
5. Use one training seed, 42; this study does not claim a multi-seed replication.

Compare a same-layer map (identity layer mixing, same feature-map architecture) and
closed-form ridge for every source/target layer pair. Ridge uses an unpenalized intercept,
the registered penalty grid, and validation selection per cell. Normalization uses scalar
per-layer population mean/std pooled over training prompts and hidden coordinates;
denormalize with the target layer's training statistics before patching.

Run MATCHA and same-layer maps over target layers 1–25. Ridge stitching uses Gemma
{8, 12, 15, 16, 18, 22} × Ministral {12, 16, 18, 20, 23, 24}. Conditions are correct Gemma
donor, wrong Gemma donor, shuffled correct donor, random vector, and exact native self
replacement. The random direction is matched to the mapped Gemma-correct vector's L2
norm for that item/map/target layer. Both-right map-noop survival is a separate diagnostic.

Before accepting trials, baseline top token must reproduce the frozen wrong token,
self replacement must leave logits exactly unchanged, and the prefill cache must remain
unchanged. Save per-item atomic records and manifest-bound resumes. Failed checks stop
the run for investigation; do not silently discard items or change selection.

## Outcomes and inference

Record float32 logit(c) − logit(w), raw-logit argmax, hit (argmax equals c), and winner
(c / w / other). The two confirmatory MATCHA contrasts on primary items are:

- Correct donor minus wrong donor hit rate.
- Correct donor minus shuffled donor hit rate.

For each question, average paired hit differences over its selected prompts and target
layers 1–25, then average questions equally. Bootstrap whole questions with replacement,
2,000 draws, seed 42, using identical resamples across conditions/maps/layers. Report
nominal 95% percentile intervals for each contrast without a familywise significance claim.
Best-layer findings are descriptive, not a basis for confirmatory layer selection.

Report layerwise curves, no-op survival, whose target token wins, held-out map R2/cosine/
retrieval, validation-averaged MATCHA layer weights, and the ridge alignment grid.
The within-Ministral repair curve is a contextual reference, not a mathematical upper
bound. The Gemma 15/16 → Ministral 23/24 ridge comparison is descriptive. Baseline maps
and the optional secondary population are reported separately from confirmatory contrasts.

A hit establishes first-token repair, not correctness of a fully generated answer. A map
is trained to reconstruct Ministral's own states, including wrong-answer states; good
offline fit is not evidence of causal transfer. Null and damaging interventions remain
valid outcomes.

## Provenance and amendments

`Numerical/design.json` binds the evaluation JSON, code, source answers, tokenizer export,
LIMA split/audit, and input hashes. `Inputs/`, `data/`, `Scripts/scoring.py`, and finished
runs remain unchanged. `Inputs/SOURCES.sha256` retains the original copied requirements
hash; the documented later dependency change removed unused conflicting `mistral-common`
and corrected the loader-command comment. The current requirements hash is registered
separately in the design.

Before activation collection, verify the committed registration with:

```bash
python -I Scripts/check_preregistration.py
```

Any subsequent protocol amendment must be explained and committed before the affected
results. Do not overwrite an earlier registration or let intervention outcomes feed back
into item selection, map training, or map hyperparameter selection.
