# QA paraphrases and answer decisions

How can five paraphrases of the same trivia question produce different answers, and how does transferring a residual activation between those runs change the decision?

The original mechanistic study evaluates Qwen3.5-0.8B on 100 fixed TriviaQA question groups: the original question and five frozen paraphrases per group, for 600 prompts. It combines ordinary answer scoring, standard logit lens across all 24 blocks, correct/wrong candidate-token comparisons, and controlled activation patching. A later stage copies only a subset of residual channels, to test whether a small part of a layer is enough to change the answer. An expanded evaluation covers all 2,000 questions and 12,000 prompts; its accuracy, paraphrase-sensitivity, layer, and patching results are reported below. The released dataset is the starting input. No paraphrase-generation service or workflow is needed.

## Results to share

Start with [the results guide](reference/README.md). The [2,000-question results](reference/answer_eval_2000_20261021/README.md) contain figures, summary tables, and an [answer-level CSV](reference/answer_eval_2000_20261021/numerical/answers.csv) with all 12,000 outputs and scores. Send that dated folder for a results-only handoff; share the repository for code, frozen inputs, and rerun commands.

The separate [Gemma 3 1B results](reference/answer_eval_gemma3_1b_2000_20261022/README.md) repeat the evaluation on the same 2,000 questions and 12,000 wordings. Strict exact-match accuracy is **17.908% (2,149/12,000)**, compared with **12.125% (1,455/12,000)** for the saved Qwen run. The paired difference is **+5.78 percentage points**, with a 95% question-level bootstrap interval of **+4.54 to +7.05 points**. Gemma has 429 mixed-correctness groups versus Qwen's 303. See the [comparison figure](reference/answer_eval_gemma3_1b_2000_20261022/comparison/comparison.png) and [metric table](reference/answer_eval_gemma3_1b_2000_20261022/comparison/comparison.csv). This compares Gemma/CUDA with Qwen/MLX; both model and backend differ.

The completed Gemma mechanistic run contains **312,000 layer observations** and **258,804 interventions across 1,659 eligible pairs from 263 questions**. All 86,268 no-op interventions preserve the baseline logits exactly; endpoint and cache checks also pass. Across nonterminal layers, the question-balanced correct-token hit rate is 41.92% for repair versus 5.40% for unrelated donors; the wrong-token hit rate is 34.63% for reverse patching versus 3.55% for unrelated donors. These measure the selected divergent token, not full-answer correctness. See the [mechanistic summary](reference/answer_eval_gemma3_1b_2000_20261022/numerical/mechanistic_summary.json); layer 26 is excluded from these rates.

Published results retain concise experimental settings, seeds, pair selections, and review decisions. File-hash inventories and validation logs stay in gitignored `runs/`. Response-bound review identities remain because they prevent reusing a judgment for a changed answer. Seeds reproduce sampling and random choices; model/library versions and hardware can still affect generated answers.

## Quick start: reproduce the reference figures

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and clone this repository's `qa-paraphrase-study` branch. Run all commands below from the repository root, which contains this README and `pyproject.toml`. Python 3.12 is selected by `pyproject.toml`.

```bash
uv sync --locked
uv run --no-sync python scripts/summarize.py --input reference --out runs/reference
uv run --no-sync python scripts/plot.py --input runs/reference --out runs/reference/plots
```

These commands require no model download or GPU. They recompute summaries, pair-level and adjacent-layer tables, and all 23 reference PNGs from committed numerical measurements. The summary command checks frozen inputs, response-bound judgments, response/layer coverage, margin identities, and published numerical summaries. `summarize.py` computes adjacent changes within each fixed pair before aggregation; `plot.py` renders the aggregate chart, heatmap, and every question-level adjacent chart from those results.

The committed PNGs are in `reference/plots/`; regenerated figures are in `runs/reference/plots/`. Numerical inputs reproduce the findings without requiring identical inference on different hardware. Rendering details can vary with fonts and operating systems.

Both locations use this folder structure:

```text
plots/
├── overview/
│   └── correctness_overview.png
├── logit_lens/
│   ├── mixed_layer_trajectories.png
│   └── comparison_overview.png
├── patching/
│   ├── patching_heatmaps.png
│   ├── aggregate_rates.png
│   └── piano_full_answers.png
├── adjacent_layers/
│   ├── adjacent_layer_jumps.png
│   ├── adjacent_layer_heatmap.png
│   └── questions/
│       └── <question_id>_adjacent.png
└── selective/          # only after a selective-patching model run
    ├── k_target_rates.png
    ├── k_recovery.png
    ├── min_k_to_flip.png
    ├── shared_top_channels.png
    └── single_channel_scan.png
```

The adjacent-layer folder contains the complete set of 17 adjacent-layer figures from the causal patching study: the question-balanced aggregate chart, the 15-question heatmap, and 15 individual question charts. The heatmap shows signed mean changes in the final correct-minus-wrong margin, with a star marking each question's largest absolute change. Individual question charts show repair and reverse changes using relevant donors; unrelated-control values remain available in the adjacent-step tables. All these figures omit the direct-readout endpoint at layer 24. New model runs generate one individual adjacent chart per eligible patched question.

The CPU-only commands above do not produce `plots/selective/`. Those figures need a model run through `scripts/selective_patch.py` (see below).

## Dataset and provenance

The source is [TriviaQA](https://github.com/mandarjoshi90/triviaqa), distributed as [`mandarjoshi/trivia_qa`](https://huggingface.co/datasets/mandarjoshi/trivia_qa), configuration `unfiltered.nocontext`, validation split, revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`. The reference experiment below uses the original 500-question dataset; the expanded 2,000-question release is described separately below.

The 11,313 eligible rows had nonempty questions and canonical answers, deduplicated by case-folded, whitespace-normalized question text in question-ID order. Python `random.Random(20261015).sample` selected 500 rows from that ordered population; the selected rows were then sorted by question ID. After all paraphrases were frozen, seed 42 selected 100 IDs from the sorted 500, again sorted for evaluation. There was no filtering by model outcomes.

Each question has five paraphrases in this fixed order: `lexical`, `syntactic`, `formal`, `conversational`, `reordered`. They were generated by gpt-6-luna without answer labels and received assistant semantic review and structural checks. They have not been independently human-validated. Sampling seeds reproduce selections; **the frozen files, not a generation seed, reproduce the paraphrase text**.

| File | Rows and schema |
| --- | --- |
| `data/questions_2000.jsonl` | 2,000 objects: `question_id`, `question`, and TriviaQA's original `answer` object, including `value`, `aliases`, and `normalized_aliases` |
| `data/paraphrases_10000.jsonl` | 10,000 objects: `question_id`, `variant_id`, `question`, plus final provenance and quality metadata |
| `data/evaluation_questions_100.jsonl` | The 100 selected question/answer objects |
| `data/evaluation_prompts_600.jsonl` | Each selected original followed by its five paraphrases, ordered by question ID |
| `data/quality_flags.json` | Source/reference issues, scoring sensitivity, and descriptive literal-digit checks |
| `data/manifest.json` | Source revision, sampling procedure, seeds, evaluation IDs, and frozen-file hashes |

The two evaluation JSONL files retain their original bytes. The renamed question and paraphrase files retain the original 500 and 2,500 records as exact byte prefixes, followed by the new records. Some rows contain Unicode separators inside strings: read JSONL one newline-delimited record at a time. Quality flags do not change the fixed sample. Literal-digit flags can reflect harmless changes such as writing a number in words; they are not automatic exclusions. Source-flagged groups are reported separately and excluded from patch-pair selection. The scoring-sensitive Boyle group is also excluded from patching.

### Expansion to 2,000 questions

The expanded release appends new records to the original files, renamed to reflect their totals. It preserves all original 500 questions and their 2,500 paraphrases and adds **1,500 questions with 7,500 Luna paraphrases**, for **2,000 questions and 10,000 paraphrases** total. Original questions plus all variants provide 12,000 prompts, all evaluated in the answer-only run reported below. The `data/` directory remains flat and contains only the two renamed datasets, the two original evaluation files, `manifest.json`, and `quality_flags.json`. Generation/review provenance is retained locally under gitignored `runs/expansion_2000/` and is not distributed in Git. Saved IDs and updated counts are committed in `data/manifest.json`. Source issues and review flags are merged into `data/quality_flags.json`. The original mechanistic evaluation selection and original reference results still cover 100 questions; the expanded results have a separate dated gallery. `infer.py` continues to use that selection; `infer_answers.py` evaluates all 2,000 questions for accuracy and paraphrase sensitivity without collecting layer activations.

Selection uses the identical pinned source Parquet and eligibility/deduplication rules. The original 500 are first reproduced and checked against the frozen file. Their IDs are removed from the question-ID-sorted eligible population, leaving 10,813 questions. A fresh `random.Random(20261015).sample(remaining, 1500)` selects the additions, which are then sorted by ID. Both the additional and combined ID lists were saved before generation. This preserves the original sample; it is not a fresh `sample(population, 2000)` call. No model outcomes enter the selection.

Luna received 15 batches of 100 questions containing only IDs and question text. The five styles and semantic-preservation rules match the original study. The original instruction text was recovered from the local experiment artifacts and is included in `generation_instructions.txt`, with explicit input/output instructions for the extension. Three `gpt-6-luna` Codex workers authored the variants directly, without template-based paraphrasing, browsing, answers, or model results. Different Luna workers reviewed each batch; raw generation and review corrections are retained separately. The archived instruction files retain the historical paths used during generation, before provenance was moved to gitignored `runs/`. These are assistant reviews, not independent human validation. Sampling seeds reproduce selection, not paraphrase text.

The `data/` files below are committed. Every `runs/expansion_2000/` path is a local-only archive, absent from a fresh checkout.

| File | Contents |
| --- | --- |
| `data/questions_2000.jsonl` | Original 500 source objects followed by 1,500 new objects sorted by ID |
| `data/paraphrases_10000.jsonl` | Original 2,500 records followed by 7,500 new variants in question/style order |
| `runs/expansion_2000/additional_question_ids_1500.json` | Frozen IDs for the additions |
| `runs/expansion_2000/question_ids_2000.json` | Frozen IDs for the complete release |
| `runs/expansion_2000/questions_additional_1500.jsonl` | New source question/answer objects |
| `runs/expansion_2000/paraphrases_additional_7500.jsonl` | Final reviewed new paraphrases |
| `runs/expansion_2000/inputs/` | Answer-free generation/review inputs |
| `runs/expansion_2000/raw/` | Original Luna generation, grouped by question |
| `runs/expansion_2000/reviews/` | Independent Luna findings and replacements, bound to input/output hashes |
| `runs/expansion_2000/quality_flags.json` | Source issues, corrections, and descriptive literal-digit checks |
| `runs/expansion_2000/selection_manifest.json` | Selection procedure and hashes frozen before generation |
| `runs/expansion_2000/manifest.json` | Final counts, provenance, and artifact hashes |

The following archive-maintenance commands require the local `runs/expansion_2000/` artifacts. They are not needed to use the committed datasets or reproduce the reference analysis. To reproduce the selection locally, use Python 3.12 with `pyarrow` installed and supply the validation Parquet from the pinned dataset revision. Its required SHA-256 is recorded in both manifests; an incorrect source is rejected. Existing selection artifacts are checked rather than overwritten:

```bash
python scripts/prepare_expansion.py --source /path/to/validation-00000-of-00001.parquet
python scripts/finalize_expansion.py --check
```

The second command uses only the standard library. It checks exact original-record prefix hashes, saved ID coverage, answer-free inputs, independent review coverage and hashes, five distinct nonempty variants per new question, corrections, and exact assembly of the final paraphrases. It does not call a model or regenerate text. Without `--check`, it validates the assembled records and rebuilds the current metadata from the archived generation/review records. The original manifest and quality flags are archived as `legacy_manifest.json` and `legacy_quality_flags.json` under `runs/expansion_2000/`. Reference analysis does not depend on the ignored archive: it validates the frozen datasets, response-bound judgments, coverage, and published summary values. The original reference measurements are retained; their model and patching settings are in `reference/experiment_settings.json`.

## Run the model pipeline

### Gemma 3 1B: full 2,000-question CUDA experiment

The expanded workflow also supports the original, **unquantized BF16**
`google/gemma-3-1b-it` checkpoint, pinned to revision
`dcc83ea841ab6100d6b47a070329e1ba4cf78752`. It requires Linux, a BF16-capable
NVIDIA GPU, and a driver compatible with the locked CUDA 13.0 environment.
The commands below have no cloud-provider dependency. Accept the model's
Hugging Face access terms and authenticate before downloading.

Gemma uses 26 layers and 1,152 residual channels. Its pinned native chat template
places the unchanged short-answer instruction at the start of the first user
turn. Generation remains greedy, seed 42, batch size 1, maximum 48 generated
tokens and 1,024 prompt tokens, with no truncation. Stop IDs are 1 and 106;
the checkpoint's sampling defaults are not used. Gemma has no thinking-mode
switch, recorded as `null` rather than passing a Qwen-only template option.
Model/template hashes, architecture, package versions, precision, and hardware
are recorded with every run. The existing Qwen defaults remain available.

```bash
uv sync --locked --extra cuda
uv run --no-sync python scripts/download_model.py \
  --model-id google/gemma-3-1b-it --out models/gemma-3-1b-it
uv run --no-sync python scripts/check_backend.py \
  --backend cuda --model models/gemma-3-1b-it

uv run --no-sync python scripts/infer_answers.py \
  --backend cuda --model models/gemma-3-1b-it \
  --question-ids bb_6860,jp_3598 --out runs/answer_eval_gemma3_1b_2000_new/smoke
uv run --no-sync python scripts/capture_answers.py \
  --backend cuda --model models/gemma-3-1b-it \
  --answers runs/answer_eval_gemma3_1b_2000_new/smoke \
  --out runs/answer_eval_gemma3_1b_2000_new/smoke_capture

uv run --no-sync python scripts/infer_answers.py \
  --backend cuda --model models/gemma-3-1b-it \
  --out runs/answer_eval_gemma3_1b_2000_new/full
uv run --no-sync python scripts/summarize_answers.py \
  --run runs/answer_eval_gemma3_1b_2000_new/full
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic --stage review-template
```

Review every group in `mechanistic/review_responses.jsonl` against the frozen
questions and aliases. Copy `review_template.json` to `review_notes.json`,
record conservative `group_exclusions` (ID to reason) and `response_exclusions`
(ID to excluded variant IDs), and remove each ID from `pending_question_ids`
only after inspection. Preserve response identities and the question-file hash.
Review is solely for patch eligibility; automated accuracy labels stay fixed.
Never reuse Qwen's eligibility decisions for Gemma responses.

```bash
uv run --no-sync python scripts/capture_answers.py \
  --backend cuda --model models/gemma-3-1b-it \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --out runs/answer_eval_gemma3_1b_2000_new/mechanistic
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic --stage prepare \
  --review runs/answer_eval_gemma3_1b_2000_new/mechanistic/review_notes.json
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic --stage candidates \
  --backend cuda --model models/gemma-3-1b-it
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic --stage patch \
  --backend cuda --model models/gemma-3-1b-it --limit-pairs 10
# Repeat the preceding command without --limit-pairs to finish all selected pairs.
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic --stage summarize
uv run --no-sync python scripts/compare_models.py \
  --baseline reference/answer_eval_2000_20261021 \
  --candidate runs/answer_eval_gemma3_1b_2000_new/full \
  --out runs/answer_eval_gemma3_1b_2000_new/comparison
mkdir -p reference/answer_eval_gemma3_1b_2000_new
cp -R runs/answer_eval_gemma3_1b_2000_new/comparison reference/answer_eval_gemma3_1b_2000_new/
uv run --no-sync python scripts/plot_expansion.py \
  --answers runs/answer_eval_gemma3_1b_2000_new/full \
  --run runs/answer_eval_gemma3_1b_2000_new/mechanistic \
  --out reference/answer_eval_gemma3_1b_2000_new --stage all
```

The full run has 12,000 answers and 312,000 layer observations. Each selected
pair has 156 interventions (six conditions × 26 layers). Layer 26 is the
direct-readout endpoint and is excluded from peaks and nonterminal rates.
Gemma tables use `before_endpoint` / `at_some_nonterminal_layer` metric names;
legacy Qwen tables retain their published `before24` / `1_to_23` names.
Selective-channel patching remains restricted to the original Qwen study.

For parallel patching, run the `--stage patch` command on separate GPUs with
the same shared run directory and `--num-shards 4 --shard-index N`, once for
each `N` from 0 through 3. Each worker gets a disjoint, deterministic slice
of the full pair selection; donors, layer sweeps, and controls are unchanged.
Never run two workers for the same shard simultaneously. After all workers
finish, run `expand_mechanistic.py` with the same `--answers` and `--run`
arguments and `--stage collect-patches` before summarizing. Collection rejects
missing pairs and records belonging to a different selection. The ordinary
single-worker command above needs no collection step.

The comparison joins identical questions and wordings, resampling all six
wordings together with 2,000 paired bootstrap draws and seed 42. It compares
the saved **Qwen/MLX** run with **Gemma/CUDA**, so both model and backend differ.
Token IDs and layer numbers are model-specific, and mechanistic pair selections
can cover different questions. Raw outputs and checkpoints stay in ignored
`runs/`; publish the new gallery separately from Qwen's saved results.

CPU regression checks: `uv run --no-sync python -m unittest discover -s tests -v`.
Runs resume only with matching code, inputs, configuration, and hardware.

### Original Qwen setup

Choose one backend in a clean uv environment. Both use the original, unquantized checkpoint and tokenizer from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), revision:

```text
2fc06364715b967f1860aea9cf38778875588b17
```

Apple Silicon with Metal:

```bash
uv sync --locked --extra mlx
export QA_BACKEND=mlx
```

NVIDIA GPU on Linux with BF16 support and a driver compatible with CUDA 13.0:

```bash
uv sync --locked --extra cuda
export QA_BACKEND=cuda
```

The lockfile selects MLX 0.32.4 / MLX-LM 0.32.0 or PyTorch 2.14.1 from the official CUDA wheel index, with Transformers 5.20.0. The CUDA path uses eager attention and reference recurrent operators. Do not add optional convolution/FLA kernels to that environment. Neither backend automatically quantizes or falls back to another precision.

Download the pinned model and tokenizer once:

```bash
uv run --no-sync python scripts/download_model.py --out models/qwen3.5-0.8b
```

The downloader verifies the revision and writes artifact hashes. To copy an existing pinned Hugging Face snapshot without network access, add `--offline --cache-dir /path/to/huggingface/hub`. All later model commands use the local model directory.

Run a 12-prompt smoke sample covering Piano and the shared-prefix Lake comparison:

```bash
uv run --no-sync python scripts/infer.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b \
  --question-ids bb_6860,jp_3598 --out runs/smoke
```

Run the full fixed evaluation:

```bash
uv run --no-sync python scripts/infer.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --out runs/new
uv run --no-sync python scripts/score.py --run runs/new
```

The model receives the exact system instruction `Answer the trivia question with only the short answer. Do not explain.` Chat formatting uses the pinned template with `enable_thinking=False`, `add_generation_prompt=True`, and no additional tokenizer special tokens. Decoding is greedy with local seed 42, batch size 1, at most 48 generated tokens, and at most 1,024 prompt tokens. Oversized prompts cause an error rather than truncation. Token IDs include the terminal token emitted by the inference loop; `finish_reason` and `at_token_limit` remain explicit.

### Scoring changed responses

Strict normalized alias exact matching, matching after removing a short answer preamble, and reviewed correctness are separate fields. Alias containment is a review aid, not automatic correctness.

`annotations/correctness.jsonl` contains all 600 reference judgments and identifies the 28 overrides. These are assistant judgments against dataset references, not independent human fact checks. A judgment is reused only when question/variant, exact response text, token IDs, and response hash match. Changed responses always require review, even if their question and variant are unchanged.

If `runs/new/review_required.jsonl` is nonempty, edit its rows:

- Set `correct` to `true` or `false` after checking the complete response against the question and aliases.
- Set `direct_answer` to `true` only for a direct candidate answer; use `false` for preambles, explanations, circular non-answers, or other responses unsuitable as direct patch candidates.
- Supply a short `reason`. Preserve all response identity fields.
- Optionally supply `candidate_surface` for an explicitly chosen phrase in a longer response, preserving leading spaces. This adds a descriptive candidate probe; it does not make the response eligible for direct-answer patching.

Then rerun scoring:

```bash
uv run --no-sync python scripts/score.py \
  --run runs/new --review runs/new/review_required.jsonl
```

Edited files are preserved and accepted decisions accumulate in `review_decisions.jsonl`, always bound to response identity. Unresolved rows go to `remaining_review.jsonl` (or a numbered filename if it already exists). Use the filename printed by scoring for another review round. Strict results are available while review is pending.

When a formerly uniform question becomes mixed, scoring can also request direct-answer eligibility for its unchanged responses. Their published correctness does not automatically establish eligibility for a new patch comparison. Keep or revise the prefilled correctness and reason, then fill `direct_answer` and rerun scoring with the completed review file.

Once review is complete, continue:

```bash
uv run --no-sync python scripts/analyze_layers.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --run runs/new

uv run --no-sync python scripts/patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b \
  --run runs/new --limit-pairs 1

uv run --no-sync python scripts/patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --run runs/new

uv run --no-sync python scripts/selective_patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b \
  --run runs/new --limit-pairs 1

uv run --no-sync python scripts/selective_patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --run runs/new

uv run --no-sync python scripts/summarize.py \
  --input runs/new --out runs/new/analysis
uv run --no-sync python scripts/plot.py \
  --input runs/new/analysis --out runs/new/plots
```

The one-pair command is a small intervention check; the next command resumes the full selection. Changed responses and correctness can change which questions are mixed, the candidate phrases, eligible correct/incorrect pairs, and unrelated donors. A smoke subset may have no eligible unrelated donor; use the full evaluation for the controlled patching study. Unsupported comparisons with no non-EOS divergent token are excluded with a reason.

Selective patching is documented in the next section. It must run after whole-layer `patch.py` on the same run directory.

## What changed: copying part of a layer instead of the whole layer

The original pipeline asks: *if we copy the entire residual vector from a correct paraphrase into a wrong one, at which transformer layer does the next-token decision move?* That is whole-layer patching: all **1,024** hidden numbers at one site.

The new stage asks a smaller question: *do we need all 1,024 numbers, or is a subset enough?* Same pairs, same last prompt token, same peak layers — but only `k` channels are copied.

### How the new pipeline works

Nothing about scoring or whole-layer patching changed in spirit. Selective patching is an extra step after a completed `patch.py` run.

1. **Download the pinned model once** (about 1.6 GB of unquantized weights, plus tokenizer files). Use `scripts/download_model.py`; it checks the Hugging Face revision `2fc06364715b967f1860aea9cf38778875588b17`.
2. **`infer.py`** greedily answers each prompt and stores last-token residuals.
3. **`score.py`** marks answers correct or wrong. If the generated text matches `annotations/correctness.jsonl`, those judgments are reused. New text must be reviewed by hand.
4. **`analyze_layers.py`** compares correct vs wrong answer tokens layer by layer (logit lens).
5. **`patch.py`** copies the **full** 1,024-d residual from a donor run into a target run, one layer at a time. This is still required: selective patching uses it to pick peak layers and to check that copying all 1,024 channels matches the old result.
6. **`selective_patch.py`** copies only `k` channels at those peak layers (layers 1–23). It ranks channels by how different the two runs are, then tries three ways of choosing which `k` to copy.
7. **`summarize.py`** and **`plot.py`** turn the JSONL into tables and `plots/selective/`.

The copy always happens in one place: the **last token of the prompt** (the vector used to pick the first answer token), at a **layer that already moved the score** in whole-layer patching. Earlier words in the question are not patched. Layer 24 is still only a “paste the donor’s final readout” check and is not chosen as a peak layer.

New code:

| Piece | Role |
| --- | --- |
| `scripts/selective_patch.py` | Channel ranking, k-grid, optional single-channel scan |
| `Backend.mix_residual` in `backend_mlx.py` / `backend_cuda.py` | Copy selected hidden coordinates in BF16 |
| `summarize.py` / `plot.py` | Selective tables and PNGs when `selective_patches.jsonl` exists |

`run_manifest.json` hashes every file in `scripts/`. After editing those files, start a **new** directory under `runs/` rather than resuming an old one.

### Environment

Same as the rest of the model pipeline. From the repository root, with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12:

```bash
# Apple Silicon
uv sync --locked --extra mlx
export QA_BACKEND=mlx

# or NVIDIA Linux with CUDA 13 / BF16
uv sync --locked --extra cuda
export QA_BACKEND=cuda

uv run --no-sync python scripts/download_model.py --out models/qwen3.5-0.8b
```

Need: the `mlx` or `cuda` extra (not just CPU `uv sync --locked`), Hugging Face access for the first download, and roughly 8 GB unified memory or GPU VRAM plus 10 GB disk. No extra packages beyond the lockfile. The model is not in git; `models/` is ignored.

CPU-only `summarize.py` / `plot.py` on `reference/` still work without the checkpoint. They will not emit selective figures unless `selective_patches.jsonl` is present.

### Reproduce the 4-question selective run

The numbers in the results section below come from `runs/qwen_selective`: four mixed questions plus three always-correct donor questions (42 prompts, 27 pairs). Unrelated-control donors need at least one always-correct other question in the same run.

```bash
uv run --no-sync python scripts/infer.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b \
  --question-ids bb_6860,jp_3598,dpql_608,sfq_2764,dpql_2636,jp_1808,qw_93 \
  --out runs/qwen_selective

uv run --no-sync python scripts/score.py --run runs/qwen_selective
uv run --no-sync python scripts/analyze_layers.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --run runs/qwen_selective
uv run --no-sync python scripts/patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b --run runs/qwen_selective
uv run --no-sync python scripts/selective_patch.py \
  --backend "$QA_BACKEND" --model models/qwen3.5-0.8b \
  --run runs/qwen_selective --scan-top 16
uv run --no-sync python scripts/summarize.py \
  --input runs/qwen_selective --out runs/qwen_selective/analysis
uv run --no-sync python scripts/plot.py \
  --input runs/qwen_selective/analysis --out runs/qwen_selective/plots
```

`--scan-top 16` also patches each of the 16 largest-difference channels **alone**. Optional `--layers 15,23` overrides peak-layer choice; `--ks` and `--sets` change the grid. Copying no channels must leave logits unchanged; `k=1024` must match the stored whole-layer patch.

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

## Full 2,000-question answer evaluation — 2026-10-21

**Completed: 2,000 questions, five paraphrases each, and 12,000 generated answers.** The model is the same pinned, unquantized BF16 Qwen3.5-0.8B checkpoint. This MLX run used the existing short-answer system prompt, `enable_thinking=False`, greedy decoding, seed 42, batch size 1, and at most 48 new tokens. All question IDs were included; there was no filtering by model outcomes. This answer stage measures accuracy and paraphrase sensitivity. The additional layer and activation-patching experiments use the same saved answers in a separate `mechanistic/` directory, described below.

The primary metric is the repository's **normalized exact match** against the canonical TriviaQA answer and supplied aliases: case, punctuation, whitespace, and articles are normalized by `score_answer`. The full set has **not undergone a new response-by-response correctness review**. The separate eligibility review for mechanistic pairs described below does not change these automated scores. Removing the recognized leading answer prefixes (`clean_exact_match`) gives the same counts. Thus, these metrics should be compared with the original study's exact-match results, not its assistant-reviewed accuracy.

| Wording | Exact-match correct | Accuracy |
| --- | ---: | ---: |
| Original | 228 / 2,000 | 11.40% |
| Lexical | 255 / 2,000 | 12.75% |
| Syntactic | 247 / 2,000 | 12.35% |
| Formal | 250 / 2,000 | 12.50% |
| Conversational | 238 / 2,000 | 11.90% |
| Reordered | 237 / 2,000 | 11.85% |
| All five paraphrases | 1,227 / 10,000 | 12.27% |
| All six wordings | 1,455 / 12,000 | **12.125%** |

The overall accuracy has a **95% question-bootstrap interval of 10.88–13.42%**. Original-question accuracy is 11.40% (10.05–12.75%), and pooled paraphrase accuracy is 12.27% (11.00–13.56%). The paired mean difference is **+0.87 percentage points** for paraphrases, with a bootstrap interval of **+0.09 to +1.73 points**. These intervals use 2,000 bootstrap draws with seed 42, resampling original-question groups and keeping all six variants together. The small average increase coexists with substantial changes on individual questions; the style rankings above are descriptive.

| Correctness across the six wordings | Questions | Share |
| --- | ---: | ---: |
| All six exact-match correct | 110 | 5.50% |
| Some correct, some incorrect | **303** | **15.15%** |
| All six exact-match incorrect | 1,587 | 79.35% |

The mixed-question rate has a 95% question-bootstrap interval of **13.65–16.70%**. Restricting the comparison to the five paraphrases gives 290 mixed groups (14.50%). Of 228 questions answered correctly in their original wording, **118** have at least one incorrect paraphrase response. Of 1,772 originally incorrect questions, **185** have at least one correct paraphrase response. These 118 + 185 questions account for all 303 mixed groups.

Across 10,000 original–paraphrase pairs, **269** flip from exact-match correct to incorrect and **356** flip from incorrect to correct: **625 correctness flips (6.25%)**. Separately, **6,092 pairs (60.92%)** change their normalized answer string. Only **258 questions (12.90%)** produce the same normalized answer across all six wordings. Answer-string changes are not necessarily semantic disagreements: different accepted aliases can express the same answer, and different wrong strings can fail the same exact-match test.

### Coverage and comparison with previous results

| Question set within this run | Prompts | Exact-match correct | Accuracy | Mixed groups |
| --- | ---: | ---: | ---: | ---: |
| Original evaluation 100 | 600 | 69 | 11.50% | 13 / 100 |
| Original generation pool of 500 | 3,000 | 419 | 13.97% | 83 / 500 |
| Additional 1,500 questions | 9,000 | 1,036 | 11.51% | 220 / 1,500 |
| Entire 2,000-question pool | 12,000 | 1,455 | 12.125% | 303 / 2,000 |

The 100-question row is contained in the 500-question row. **All 600 overlapping responses exactly reproduce the original reference text and token IDs.** The original reference measurements, judgments, and patching results remain unchanged. The new 303 mixed groups are defined by exact matching; they are not a count of reviewed or patching-eligible questions.

There are 233 source-flagged question groups. Among the remaining **1,767** groups, accuracy is **1,325 / 10,602 (12.50%)**, with **276 mixed groups (15.62%)**. All groups remain included in the primary result. Source ambiguity, incomplete aliases, and paraphrase quality can affect these scores; the paraphrases have assistant reviews but no independent human validation.

The inference loop completed in approximately **26.6 minutes**, producing 79,066 tokens. The longest prompt was 172 tokens, below the 1,024-token input limit. There were **37 length-terminated responses**; 40 responses reached the 48-token threshold, including three that stopped at EOS at that threshold. All 12,000 prompt/response identities and all six-variant group memberships passed validation.

### Reproduce and locate this evaluation

After the existing MLX environment/model setup, use a new output directory for a new experiment. Repeating the same inference command resumes matching checkpoints; changed code, configuration, or data requires another directory.

```bash
uv run --no-sync python scripts/infer_answers.py \
  --backend mlx --model models/qwen3.5-0.8b \
  --out runs/answer_eval_2000_new/full
uv run --no-sync python scripts/summarize_answers.py \
  --run runs/answer_eval_2000_new/full
```

The completed run is stored locally in **`runs/answer_eval_2000_20261021/`**, separate from all earlier results. The entire run folder is gitignored; the figures and reusable numerical tables are published in `reference/answer_eval_2000_20261021/`.

```text
runs/answer_eval_2000_20261021/
├── smoke/                          # 12-prompt compatibility check
└── full/
    ├── run_manifest.json           # pinned model, settings, IDs, input/code hashes
    ├── inputs/                     # all 2,000 questions and 12,000 frozen prompts
    ├── inference.log
    ├── inference/
    │   ├── records/                # one resumable checkpoint per prompt
    │   ├── responses.jsonl         # all 12,000 answers, token IDs and logprobs
    │   ├── progress.json
    │   └── completion.json         # coverage, token counts, timing and limits
    └── analysis/
        ├── summary.json           # accuracy, sensitivity, subsets and intervals
        ├── scored_responses.jsonl
        ├── per_variant.csv
        ├── question_metrics.json
        ├── question_metrics.csv
        ├── reference_response_changes.jsonl  # empty: all 600 match
        ├── analysis_manifest.json
        ├── render_plots.py
        └── plots/
            ├── accuracy_and_sensitivity.png
            └── accuracy_and_sensitivity.svg
```

## Expanded mechanistic experiments and plot gallery

The expanded figures are organized in [reference/answer_eval_2000_20261021/README.md](reference/answer_eval_2000_20261021/README.md), separate from the original 100-question gallery. Accuracy and sensitivity figures use normalized alias exact match. The mechanistic extension keeps those labels and adds a separate assistant review of **patch eligibility**, rather than relabeling automated scores as reviewed accuracy.

**Completed: 173,664 interventions, including 57,888 no-op checks.** All full-vocabulary no-op comparisons have zero logit error; endpoint donor-readout, continuation-path, and cache-immutability checks also passed.

| Intervention | Pairs selecting the target token at some layer 1–23 | Question-balanced target-token rate across layers 1–23 |
| --- | ---: | ---: |
| Repair: correct donor → incorrect target | 1,149 / 1,206 (95.27%) | 29.90% |
| Unrelated donor → incorrect target | 420 / 1,206 (34.83%) | 7.40% |
| Reverse: incorrect donor → correct target | 1,163 / 1,206 (96.43%) | 25.75% |
| Unrelated donor → correct target | 398 / 1,206 (33.00%) | 6.17% |

The target is the correct candidate token for repair and its unrelated control, and the wrong candidate token for reverse and its control. The “some layer” column searches across 23 sites; the last column averages all nonterminal sites within each question and then weights questions equally. **Token flips are not complete-answer accuracy.** There is at least one repaired pair in 201/202 questions and at least one reversed pair in 201/202. The 720 Piano/trumpet continuations all stopped at EOS.

The question-balanced largest repair increase is **22→23 (+0.4196 logit margin)**; the largest reverse decrease is **14→15 (−0.4182)**. These are the same aggregate step locations as the original reference, under the expanded EM-defined selection. Individual question peaks vary. Layer searches and correlated question/pair measurements make these descriptive findings, not independent replications or localization of knowledge-storing weights.

The eligibility review covers all **276 source-unflagged EM-mixed groups** (1,656 responses). It conservatively excludes **67 groups** for ambiguous sources, aliases, answer specificity, or format-dependent contrasts. For example, “15 inches” versus “15” is an exact-match disagreement without a substantive answer disagreement. Remaining preambles, explanations, non-answers, ambiguous alternatives, and responses at the generation limit are excluded individually. These decisions do not change the 2,000-question accuracy results. The review is an assistant assessment against the supplied question/reference, not independent human validation or external fact checking.

The selection contains **1,206 pairs across 202 questions**. It uses all eligible correct/incorrect Cartesian pairs, six intervention conditions, and 24 complete-block residual sites. Unrelated donors come from source-unflagged, always-EM-correct groups; their selected output must also normalize to the canonical answer. Seed 42 chooses among the five nearest prompt lengths, and shared answer prefixes are supplied to each donor. The canonical-answer restriction and eligibility review make this a conservative EM-defined extension, not an exact replication of the original reviewed pair selection.

The saved answer text and token IDs remain fixed. `capture_answers.py` captures all 24 layers for each of the 12,000 prompts and checks that the first token and its log probability exactly match saved generation. Candidate probes use the observed eligible answer phrases, with teacher-forced shared-prefix probes where needed. The patch engine checks full-vocabulary no-op equality, direct-donor equality at layer 24, and cache immutability. Layer 24 is excluded from peak searches. Aggregate patch rates weight questions equally.

The gallery contains accuracy and sensitivity charts, logit-lens examples, competing-candidate trajectories, repair/reverse rates, Piano/trumpet full continuations, paginated patch and adjacent-layer heatmaps, and an adjacent-layer chart for each eligible question. Heatmap pages contain at most 40 questions in sorted ID order. Logit-lens examples follow the original deterministic rule: prefer an available single-token alias, then groups closest to three correct variants, then question ID; groups excluded by eligibility review are omitted.

All **12,000 generation-parity checks** passed, with **288,000 layer readouts** recorded. All **14,400 overlapping layer rows** (600 original reference prompts × 24 layers) reproduce the original measurements exactly. The **7,008 overlapping repair/reverse/no-op trials across 73 original pairs**, including their saved continuations where applicable, also reproduce the original measurements exactly. Unrelated controls use donors from the expanded pool. The original reference measurements are unchanged.

The raw captures, candidate curves, patch checkpoints, logs, and full analysis stay under `runs/answer_eval_2000_20261021/mechanistic/`. Compact summaries, answer-level CSVs, response-bound eligibility decisions, selected pair IDs, and experimental settings are published with the gallery in `numerical/`.

To reproduce after generating and summarizing the full answer run:

```bash
uv run --no-sync python scripts/capture_answers.py \
  --answers runs/answer_eval_2000_new/full \
  --out runs/answer_eval_2000_new/mechanistic \
  --backend mlx --model models/qwen3.5-0.8b
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_2000_new/full \
  --run runs/answer_eval_2000_new/mechanistic --stage prepare \
  --review reference/answer_eval_2000_20261021/numerical/review_notes.json
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_2000_new/full \
  --run runs/answer_eval_2000_new/mechanistic --stage candidates
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_2000_new/full \
  --run runs/answer_eval_2000_new/mechanistic --stage patch
uv run --no-sync python scripts/expand_mechanistic.py \
  --answers runs/answer_eval_2000_new/full \
  --run runs/answer_eval_2000_new/mechanistic --stage summarize
uv run --no-sync python scripts/plot_expansion.py \
  --answers runs/answer_eval_2000_new/full \
  --run runs/answer_eval_2000_new/mechanistic \
  --out reference/answer_eval_2000_new --stage all
```

Candidate and patch commands default to the local MLX model; pass `--backend cuda --model <path>` for a corresponding CUDA run. Saved eligibility decisions can only be reused for identical responses and question references. Changed or newly mixed responses require another eligibility review. Inference, capture, candidate, and patch records are resumable only when their bound inputs and configurations match. Plotting and numerical summarization do not load a model.

## Reference findings and limits

Strict exact matching gives **69/600** correct responses; assistant-reviewed scoring gives **82/600**. Reviewed groups comprise 18 mixed, 6 always correct, and 76 always incorrect. Ten groups have source/reference flags. Among unflagged groups there are 17 mixed, 5 always correct, and 68 always incorrect. Accepting “Boyle's Law” as identifying Robert Boyle is a documented scoring sensitivity.

The controlled patching selection contains **91 pairs from 15 eligible mixed questions**, with six conditions across 24 layers: **13,104 interventions**, including **4,368 no-op trials**. At some layer 1–23, repair makes the correct token the global winner for **89/91** pairs; unrelated donors do so for **31/91**. Reverse makes the wrong token win for **89/91**, compared with **55/91** under unrelated donors. There are **720** complete Piano/trumpet continuations. Margin improvement without either candidate winning occurs in 219 unrelated-to-wrong trials.

The question-balanced largest repair increase is 22→23, approximately +0.395 logit margin; the largest reverse decrease is 14→15, approximately −0.359. Individual questions and pairs can peak elsewhere.

Pairs share questions and variants; searching across layers is descriptive rather than independent replication. BF16 numerical differences across execution paths, libraries, and hardware can change near ties, generated answers, judgments, and eligible pairs. Seeds do not guarantee identical MLX/CUDA responses. Residual patching supplies coarse causal evidence about the implemented intervention, not the location of knowledge-storing neurons or weights.

## Outputs and resource guidance

The original measurements directly under `reference/` and its `plots/` tree preserve the 100-question study. Raw new experiment outputs live in named directories under `runs/`. The expanded run has a separate published gallery and compact numerical artifacts under `reference/answer_eval_2000_20261021/`. Raw run artifacts include:

- `responses.jsonl`, `records/`, and `layer_metrics.csv`: inference, stopping information, and 24-layer readouts.
- `activations/`: local last-position residuals used for candidate probes; never committed.
- `scored_responses.jsonl`, review JSONL, and `question_groups.json`: separate scores and reviewed grouping.
- `candidate_spec.json`, `candidate_curves.jsonl`, and exclusions: prompt and conditional probes.
- `pair_selection.json`, `patch_records/`, and `patches.jsonl`: selected donors, full intervention grid, numerical safeguards, and continuations.
- `selective_manifest.json`, `selective_records/`, and `selective_patches.jsonl`: channel rankings, k-subset interventions, and optional single-channel scans.
- `analysis/`: summary JSON, response and pair tables, adjacent-step tables, selective k-curves when present, and numerical plot inputs.
- `plots/`: PNGs organized into `overview/`, `logit_lens/`, `patching/`, `adjacent_layers/`, and `selective/`; individual adjacent charts are under `adjacent_layers/questions/`. No HTML is produced.

Local run manifests record backend, hardware/runtime provenance, package versions, dtypes, checkpoint revision, seeds, prompt IDs, and input/code hashes. They remain in ignored `runs/`. Resume requires matching configuration; choose a new run directory after changing the implementation or inputs. Published `experiment_settings.json` files retain scientific settings and pinned model revisions. File-hash inventories, publication source bindings, and validation logs stay in ignored `runs/`; archived publication bookkeeping is under `runs/publication_bookkeeping/`. The dataset manifest and response identities used by scoring/review checks remain in place.

Planning estimates: allow at least 8 GB unified memory or GPU VRAM and 10 GB free disk for packages, checkpoint downloads, and outputs; operating-system and allocator overhead vary. These are estimates, not measured requirements or runtime promises. Reference plotting needs only a CPU environment. The unquantized language weights alone are roughly 1.6 GB; checkpoint and package downloads can include additional components.

## Attribution and redistribution

TriviaQA: Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer, *TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension*, ACL 2017. [Paper](https://aclanthology.org/P17-1147/). The upstream project applies Apache-2.0 to its code and data. Retain `licenses/TriviaQA-LICENSE` and the attribution notices when redistributing the selected data. Selection, paraphrase additions, flags, and scoring annotations are described above; source questions and aliases remain unchanged.

Qwen3.5-0.8B: the Qwen team. The pinned [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md) identifies Apache-2.0 licensing. Model weights are downloaded separately and are not included in this repository. See `THIRD_PARTY_NOTICES.md` for source and license links. No separate project-wide license is assigned here to project-authored code or annotations.
