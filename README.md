# MATCHA: Gemma → Ministral activation patching

**Can a small model's hidden state help a larger model answer a question it originally gets wrong?**

This branch contains the cross-model study in CSCI 544 Group 33's *Where Does Truth Emerge?* project. We learn Gemma 3 1B IT → Ministral 3 3B activation maps on **LIMA prompts**, freeze them, and evaluate **Mode A full-replacement patching on TriviaQA**. The base language-model weights are never fine-tuned in this experiment.

**Status:** map training, held-out map evaluation, primary patching, statistical analysis and exploratory plots are complete. The confirmatory experiment **does not establish a correct-donor advantage over wrong or shuffled donors**: both pre-registered contrast intervals include zero.

## Contents

- [Results](#results)
- [Experiment overview](#experiment-overview)
- [Models and datasets](#models-and-datasets)
- [Maps, controls and measurements](#maps-controls-and-measurements)
- [Directory map](#directory-map)
- [View the results and plots](#view-the-results-and-plots)
- [Environment setup](#environment-setup)
- [How to run](#how-to-run)
- [Analysis and plot commands](#analysis-and-plot-commands)
- [Tests and verification](#tests-and-verification)
- [Artifacts and reproducibility](#artifacts-and-reproducibility)
- [Limitations and future work](#limitations-and-future-work)
- [Documentation, references and notices](#documentation-references-and-notices)

## Results

The main experiment contains **133 repair prompts across 77 questions**, plus **500 separate both-correct prompts across 275 questions**. Across registered maps, layers and conditions: **633 targets, 5,064 map-target records and 100,190 trial rows**. All recorded exact self-patching, cache-integrity and fresh-baseline checks passed.

### Confirmatory MATCHA contrasts

Within each question, average paired hit differences over selected prompt wordings and **all target layers 1–25**, then average questions equally. The question bootstrap uses 2,000 draws, seed 42, and common resamples across maps/conditions/layers within a population. Intervals are nominal 95% percentile intervals; no familywise significance claim is made.

| Contrast | Hit-rate difference | Nominal 95% CI |
|---|---:|---:|
| Correct Gemma donor − wrong Gemma donor | +0.71 percentage points | [−0.53, +2.01] |
| Correct Gemma donor − shuffled donor | +0.92 percentage points | [−0.93, +2.94] |

Both intervals include zero. This does not establish an advantage over those controls; it does not prove that the true effect is exactly zero.

### Layer-averaged diagnostics

These rates average layers 1–25 and weight questions equally. Both-correct survival uses a separate population and denominator.

| Map | Correct donor hit | Wrong donor hit | Shuffled hit | Random hit | Native self hit | Both-correct token survival |
|---|---:|---:|---:|---:|---:|---:|
| MATCHA | 13.13% | 12.42% | 12.21% | 0.76% | 0.00% | 83.40% |
| Same-layer | 12.81% | 12.52% | 11.90% | 0.74% | 0.00% | 86.28% |

Native self has 0% repair hits because the repair prompts have a deliberately wrong Ministral baseline; exact self replacement preserves it. This is a required identity check.

Descriptively, MATCHA's best target is **Ministral layer 18 (28.35%)**. The highest raw-hit cell on the registered ridge grid is **Gemma 15 → Ministral 18 (31.82%)**. Observed maxima do not select a layer for confirmatory inference.

**First-token hit is not full-answer accuracy.** A hit means the next-token argmax equals the frozen correct token `c`; this run does not generate and re-score complete patched answers.

See the [concise report](Numerical/mode_a_analysis/REPORT.md), [machine-readable analysis](Numerical/mode_a_analysis/analysis.json) and [interpretation](ANALYSIS.md).

## Experiment overview

```mermaid
flowchart LR
    A[LIMA prompts] --> B[Paired last-prompt-token states]
    B --> C[Train maps on LIMA train]
    C --> D[Select on LIMA validation]
    D --> E[Frozen Gemma-to-Ministral maps]
    F[TriviaQA greedy baselines] --> G[Frozen items and donor controls]
    G --> H[One-layer replacement trials]
    E --> H
    H --> I[Question-balanced analysis]
```

For a repair item, Gemma answers a TriviaQA prompt correctly and Ministral answers the **identical prompt** incorrectly. Capture Gemma's hidden states at the **last token of the rendered prompt**, translate them into Ministral's activation space, and replace the corresponding target-position vector at one selected Ministral block output. The remaining Ministral layers produce the next-token logits.

Each trial starts from an independent copy of the untouched target prefix cache. Patches do not accumulate. Earlier token positions retain Ministral's own cache. Generated-token positions are never aligned across tokenizers.

Layer numbers are **1-based decoder-block outputs before the final norm**. All 26 layers are captured; target layers 1–25 are patched independently, excluding endpoint layer 26. The map reconstructs **Ministral's own states**, including on prompts where Ministral is wrong, so good offline fit alone does not establish useful factual transfer.

## Models and datasets

### Models

| | Gemma | Ministral |
|---|---|---|
| Checkpoint | `google/gemma-3-1b-it` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` |
| Revision | `dcc83ea841ab6100d6b47a070329e1ba4cf78752` | `b6d637bef2393152b3da2b2fde72eecdee30557e` |
| Decoder layers | 26 | 26 |
| Hidden size | 1,152 | 3,072 |
| Class | `Gemma3ForCausalLM` | `Ministral3ForCausalLM`, text-weight key remapping |
| Tokenizer detail | Registered model chat template | `fix_mistral_regex=True`, registered chat template |
| Stop IDs | `{1,106}` | `{2}` |

Both use BF16 weights, eager attention, disabled hub kernels, deterministic CUDA, TF32 off and seed 42. The shared system instruction is rendered using each model's own template:

> Answer the trivia question with only the short answer. Do not explain.

The study-GPU Gemma baseline has **2,162/12,000** strictly correct responses (18.02%); the frozen Ministral baseline has **4,093/12,000** (34.11%). The earlier team Gemma run is preserved as context; primary item selection uses the new study-GPU Gemma labels.

### LIMA: map learning only

- Dataset: `GAIR/lima` at `68958e98267f5fb4a52a03ebcdae4ae59213fa7c`.
- Use only the unchanged first user turn, `conversations[0]`. LIMA assistant responses and correctness labels do not train the maps.
- Seed-42 90/10 split of the official 1,030 training records; official 300 test prompts held out.
- Exclude exactly `train:547`, a duplicate of `test:83`; retain the test item without reshuffling or backfilling.
- Final split: **926 train / 103 validation / 300 test**, totaling 1,329 prompts.
- Longest audited rendered prompt: 1,714 tokens across the tokenizers. LIMA cap: **2,048**, with no truncation.
- Normalized exact-text screening found no LIMA prompt overlaps with the TriviaQA wordings; this does not exclude semantic overlap.

These extraction/split choices are this study's registration, not a claim to reproduce an unspecified exact MATCHA-paper split.

### TriviaQA: evaluation only

**2,000 questions × six wordings = 12,000 prompts:** original, lexical, syntactic, formal, conversational and reordered. The TriviaQA cap stays **1,024 tokens**, with no truncation. Scoring uses the unchanged strict normalized exact-match implementation in `Scripts/scoring.py`.

Frozen A/B/C rules exclude flagged question groups, problematic responses, answer-text containment and non-distinct/stop token contrasts. Exact rules, items and donor assignments are in [design.json](Numerical/design.json) and [eval_items.json](Numerical/eval_items.json).

| Population | Prompts | Questions | Correct token `c` |
|---|---:|---:|---|
| Primary repair | 133 | 77 | Ministral's own correct first token from an eligible other wording of the same question |
| Optional secondary; not run here | 234 | 115 | First token of Gemma's correct answer text encoded with Ministral's tokenizer |
| Separate both-correct checks | 500 | 275 | Ministral's original correct first token on that prompt |

For primary repair, `w` is Ministral's original wrong first token, and `c`/`w` must be distinct and non-stop. The primary set requires an eligible other wording that Ministral answers correctly. Primary and secondary populations overlap and are not independent layer-selection sets.

TriviaQA states, labels and outcomes do not fit normalization, train maps or select map hyperparameters.

## Maps, controls and measurements

### Map fitting

Normalization fits one scalar mean and population standard deviation per model per layer, pooled over **LIMA training prompts and hidden coordinates only**. Statistics accumulate in float64 with a standard-deviation floor of `1e-6`. Neural maps use float32. Predictions are denormalized using the target layer's training statistics before injection.

| Map | Layer correspondence | Feature map |
|---|---|---|
| MATCHA | Input-dependent mixture of all 26 Gemma layers per target layer | Shared 1,152 → 3,072 projection and residual Linear–GELU–Linear FF, width 512 |
| Same-layer | Fixed identity layer mixing | Same projection and residual FF architecture |
| Ridge | One linear map per source/target pair | Float64 closed-form dual solve with unpenalized intercept; no explicit inverse |

MATCHA computes `K = X_source W_key` and `alpha = softmax(Q K^T / (sqrt(1152) * T))` over source layers, then mixes normalized source states with `alpha`. A target can draw on multiple source layers; an alpha weight does not identify an isolated source-layer causal effect.

Neural training uses MSE, AdamW with zero weight decay, batch size 32, up to 60 epochs, 10% warmup followed by cosine decay, patience 5 and seed 42. MATCHA sweeps temperature `{1,4}` × learning rate `{0.001,0.0003}`; same-layer sweeps the two learning rates. Selection/early stopping use LIMA validation only, without train-plus-validation refitting. Ridge selects per-cell penalties from `{0.001,0.01,0.1,1,10,100,1000}` on validation MSE.

Selected: **MATCHA T=1, lr=0.001, epoch 27**; **same-layer lr=0.001, epoch 31**. [frozen_maps.json](Numerical/frozen_maps.json) binds the selected checkpoint and inference-artifact hashes before TriviaQA collection. Held-out R², cosine and retrieval R@1 on the official 300 LIMA test prompts are in [map_eval.json](Maps/lima/map_eval.json).

### Mode A trial matrix

MATCHA and same-layer patch target layers **1–25**. Ridge fits all 26×26 pairs, but stitching tests only the predeclared **6×6** grid: Gemma sources `{8,12,15,16,18,22}` × Ministral targets `{12,16,18,20,23,24}`.

| Condition | Injected state / purpose |
|---|---|
| `gemma_right` | Mapped Gemma-correct state from the same prompt |
| `gemma_wrong` | Fixed eligible wrong wording of the same question; otherwise a fixed both-wrong donor from another question |
| `shuffled` | Fixed eligible Gemma-correct donor from another evaluation question |
| `random` | Isotropic random direction matched to the mapped correct-donor vector's L2 norm for this item/map/target layer |
| `self` | Fresh native Ministral state; full-vocabulary logits must remain exactly unchanged |
| `map_noop` | Separate both-correct prompt; measure survival of the original correct first token |

Denormalized mapped vectors are cast to native BF16 for **full replacement**. Random directions are deterministic per item/target layer and shared across maps. Each trial records final raw-logit argmax, float32 `logit(c) − logit(w)`, hit and winner (`c` / `w` / other). No-op trials have no defined wrong-token margin.

## Directory map

`[local only]` indicates excluded artifacts needed for full verification/regeneration. The branch includes code, provenance, JSON trials, small map metadata and published analysis.

```text
CrossModel_Study/
├── README.md                         # Study, results, setup, commands and figures
├── PREREGISTRATION.md                # Frozen pre-collection protocol
├── AGENTS.md                         # Invariants and current working notes
├── ANALYSIS.md / PLOTS.md             # Statistics, interpretation and plotting
├── COLLECTION.md / TRAINING.md       # LIMA capture and map training operations
├── TRIVIAQA_COLLECTION.md            # Evaluation-state collection
├── STITCHING.md / AUTO_BACKUP.md      # Mode A operations and verified backup
├── PUBLISHING.md                     # GitHub publication workflow
├── requirements.txt                 # Pinned Linux/CUDA production environment
├── publication.gitignore            # Extra local publication exclusions
├── .gitignore / .gitattributes       # Frozen ignore/byte-preservation rules
├── Scripts/
│   ├── load_models.py                # Pinned loaders, templates, hooks and cached steps
│   ├── scoring.py                    # Frozen strict scorer
│   ├── gemma_greedy.py               # Resumable 12,000-prompt baseline
│   ├── audit_lima.py                 # Tokenizer-only length audit
│   ├── prepare_lima.py               # Split/provenance construction
│   ├── prepare_eval_tokens.py        # Secondary tokenizer preparation
│   ├── build_eval_set.py             # Deterministic item/design construction
│   ├── study_design.py               # Protocol definitions
│   ├── check_preregistration.py      # Commit/hash/selection verification
│   ├── collect_states.py             # Paired LIMA states
│   ├── map_models.py                 # Maps and normalization
│   ├── train_maps.py                 # Fit/select/evaluate/resume
│   ├── collect_triviaqa.py           # Frozen target/donor state keys
│   ├── stitch.py                     # Registered Mode A runner
│   ├── analyze_stitching.py          # Question-balanced inference
│   ├── plots.py                      # Top-N/all-flipped prompt plots and gallery
│   ├── backup_mode_a_when_done.py    # Laptop verify/download/stop helper
│   └── reference_from_mistral_study/ # Historical patterns, not pipeline imports
├── Tests/                            # Synthetic CPU checks, no base-model downloads
├── Inputs/                           # Frozen previous-study answers and provenance
│   ├── gemma_team/
│   ├── ministral/
│   └── SOURCES.sha256
├── data/                             # TriviaQA questions, variants and quality exclusions
├── Datasets/lima/                    # Pinned raw JSONL, revision and source hashes
├── licenses/                         # Dataset notices kept with every copy
├── Maps/lima/
│   ├── selected.json / map_eval.json # Validation selection and held-out metrics
│   ├── run_manifest.json / summary.json
│   ├── matcha_alpha.png / ridge_r2.png
│   ├── normalization.pt             # [local only] Training normalization
│   ├── learned/<config>/best.pt      # [local only] Learned checkpoints
│   └── ridge/*.pt                   # [local only] Shared data and source factors
├── States/                          # [local only] Arrays and per-prompt capture records
│   ├── lima/
│   └── triviaqa/
├── Runs/
│   ├── gemma_greedy/all/             # Frozen baseline records and exports
│   └── stitching/mode_a/
│       ├── run_manifest.json / summary.json
│       ├── records/<map>/*.json      # Full per-target trials
│       └── mapped/*.npy              # [local only] Mapped donor arrays
├── Numerical/
│   ├── design.json / eval_items.json / eval_primary_review.csv
│   ├── frozen_maps.json / ministral_answer_tokens.json
│   ├── lima_length_audit/
│   ├── lima_prepared/                # Preserved initial preparation
│   ├── lima_prepared_v2/             # Final 926/103/300 split and prompts
│   ├── mode_a_analysis/              # Report, JSON/CSV, resamples and figures
│   ├── top10_prompt_flips/           # Original top-ten examples
│   └── all_prompt_flips/             # All 71 flipped prompts and plot pages
└── Backups/                          # [local only] Verified run archives
```

### Captured array shapes

| Dataset/model | Aggregate shape | Storage |
|---|---|---|
| LIMA / Gemma | `[1329,26,1152]` | float16 |
| LIMA / Ministral | `[1329,26,3072]` | float16 |
| TriviaQA / Gemma | `[902,26,1152]` | float16 |
| TriviaQA / Ministral | `[736,26,3072]` | float16 |

TriviaQA key counts differ because each model has its own required target/donor set, including keys for the optional secondary population. **Use each model's `keys.json` mapping, not row-number alignment.** LIMA uses paired shared prompt order. These are last-prompt-token states, not answer-token trajectories.

## View the results and plots

### View a clone without Python

Clone the `MATCHA` branch with full Git history:

```bash
git clone --branch MATCHA https://github.com/rasikaramanan/hallucination-patcher.git CrossModel_Study
cd CrossModel_Study
```

Read [REPORT.md](Numerical/mode_a_analysis/REPORT.md), the CSV/JSON exports, or the PNG/SVG figures. On a Windows laptop, open the local gallery from the repository root:

```powershell
Invoke-Item .\Numerical\all_prompt_flips\index.html
```

The gallery covers **all 71 prompts across 47 questions** with at least one successful MATCHA target layer, over eight pages. GitHub displays the HTML source rather than serving the gallery as a site; open the cloned file in a browser. PNGs and Markdown reports are directly viewable on GitHub.

### Main figures

![Primary repair hit rates and controls by target layer](Numerical/mode_a_analysis/figures/repair_by_layer.png)

| Figure | What it shows |
|---|---|
| [Repair by layer](Numerical/mode_a_analysis/figures/repair_by_layer.png) | MATCHA/same-layer hit rates and controls; within-Ministral is a different-cohort contextual reference |
| [MATCHA contrasts](Numerical/mode_a_analysis/figures/matcha_contrasts.png) | Correct-minus-wrong/shuffled differences and nominal pointwise 95% intervals |
| [Both-correct survival](Numerical/mode_a_analysis/figures/noop_survival.png) | Survival of the original correct first token |
| [Whose token wins](Numerical/mode_a_analysis/figures/whose_token_wins.png) | Correct, original wrong and other-token shares |
| [Ridge grid](Numerical/mode_a_analysis/figures/ridge_grid.png) | Recorded source/target cells: raw hit rate and control contrasts |
| [Norm ratios](Numerical/mode_a_analysis/figures/norm_ratios.png) | Injected versus native target-state L2 norms |
| [MATCHA layer weights](Maps/lima/matcha_alpha.png) | Alpha averaged over LIMA validation prompts |
| [Ridge reconstruction grid](Maps/lima/ridge_r2.png) | Held-out LIMA R² with validation-selected penalties |

![Recorded ridge source-to-target patch cells and control contrasts](Numerical/mode_a_analysis/figures/ridge_grid.png)

The ridge panels show the predeclared intervention grid. Their observed maxima are descriptive; the confirmatory comparison averages the MATCHA target layers.

### Prompt-level plots

Prompts rank by successful MATCHA target-layer count, then margin gain among successful layers, then ID. Multiple wordings of the same question remain separate prompts.

| Plot | Reading guide |
|---|---|
| [All 71 prompts](Numerical/all_prompt_flips/all_matcha_successful_layers.png) | Rows are prompts; columns are Ministral layers 1–25; green cells are actual correct-token flips |
| [Layer-success page](Numerical/all_prompt_flips/pages/page_01/matcha_successful_layers.png) | A star means correct donor flips while both wrong and shuffled donors fail at that layer |
| [Margin/control page](Numerical/all_prompt_flips/pages/page_01/matcha_prompt_margin_curves.png) | Donor curves, untouched baseline and dots at actual correct-token argmax hits |
| [Source → target page](Numerical/all_prompt_flips/pages/page_01/ridge_source_target_flips.png) | Ridge trials only; color is margin gain over baseline, stars are actual flips |

All pages share one ridge color scale. The [original top ten](Numerical/top10_prompt_flips/README.md) remain available. [selected_prompts.csv](Numerical/all_prompt_flips/selected_prompts.csv) includes full prompts, original answers, token IDs and layer/control details; [selected_prompt_trials.csv](Numerical/all_prompt_flips/selected_prompt_trials.csv) includes every saved map/condition trial for those prompts.

**71 prompts with any successful layer and the 13.13% layer-averaged rate measure different things.** The former selects prompts that succeed at any tested MATCHA target layer; it is an exploratory subset, not the full-population confirmatory statistic. Positive `c−w` margin alone also need not be a hit if another token has the largest logit.

## Environment setup

Run commands from the repository root unless a `cd` is shown. **Bash blocks target the Linux GPU pod; PowerShell blocks target the Windows laptop.**

Registered GPU work uses **NVIDIA RTX 4000 Ada Generation**, Linux x86-64, **Python 3.12**, and [requirements.txt](requirements.txt). Core pins include PyTorch `2.14.1+cu130`, Transformers `5.20.0` and NumPy `2.5.4`; the file pins the remaining CUDA/tokenizer dependencies and states the driver requirement. Preserve the checked environment for production numerical reproduction.

### Fresh GPU environment

For a fresh checkout and environment on the pod:

```bash
cd /workspace
git clone --branch MATCHA https://github.com/rasikaramanan/hallucination-patcher.git CrossModel_Study_registered
python3.12 -m venv /workspace/venv
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered

python -m pip uninstall -y torchvision torchaudio flash-attn xformers kernels
python -m pip install -r requirements.txt
hf auth login
python -I Scripts/load_models.py
```

Accept the Gemma model's access terms through its model repository before authenticated downloads. The loader downloads pinned checkpoints, validates both profiles and runs exact self-checks. It applies Ministral's text-decoder key remapping and repaired tokenizer, excluding the redundant consolidated weight copy. The unused conflicting `mistral-common` package is intentionally absent from this study's requirements.

Every new pod shell needs:

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered
set -o pipefail
```

Run long jobs inside `tmux`, for example `tmux new -s crossmodel`. Detach with `Ctrl+B`, then `D`; reattach with `tmux attach -t crossmodel`. `pipefail` propagates a Python failure through `tee`. Interactive `set -e` can close the SSH shell on an error and is not used here.

The production requirements target Linux/CUDA, not Windows CPU installation. Reading existing reports, figures and the local gallery requires no Python setup.

## How to run

### Choose the task first

1. **Inspect completed results:** use committed reports, CSVs, JSON trials and plots. No GPU or excluded artifacts are needed.
2. **Fully verify/regenerate this study:** restore the matching large artifacts described below. Defaults point to completed historical outputs; execution verifies/resumes only when bindings match.
3. **Create an independent replication or protocol change:** use an isolated checkout/output plan and register its inputs, selection and checkpoint freeze before collection. Newly captured/trained artifacts are not interchangeable with this branch's frozen checkpoint hashes.

**A source clone is not a self-contained one-command GPU reproduction.** Activations and checkpoints are intentionally excluded. Analysis and plotting currently invoke the full frozen verifier, so regeneration requires these artifacts even though summarization/rendering are CPU-only.

### Check the registration

This uses committed inputs/history and collects no activations:

```bash
python -I Scripts/check_preregistration.py
```

Registration commit: `ccdcd67d0f90b8b63a076ef9a23cfa6a9e45565d`. Keep full history and frozen source bytes, including root `.gitignore` and `.gitattributes`. The check reproduces item selection and verifies its provenance bindings.

### Stage command reference

These commands document execution of the registered workflow; they are **not instructions to overwrite completed outputs in a clone**. Baseline answers, preparation, evaluation items and map freeze are already committed. Restore matching artifacts for replay; do not refit into completed `Maps/lima/` to replace missing binary checkpoints.

| Stage | Command | Output / prerequisite |
|---|---|---|
| Model validation/download | `python -I Scripts/load_models.py` | Pinned model cache and authenticated access |
| Gemma greedy | `python -I Scripts/gemma_greedy.py` | `Runs/gemma_greedy/all/`; cache must already exist |
| LIMA length audit | `python -I Scripts/audit_lima.py` | `Numerical/lima_length_audit/`; tokenizer-only |
| LIMA preparation | `python -I Scripts/prepare_lima.py` | `Numerical/lima_prepared_v2/`; existing destination requires a fresh `--out` |
| Secondary answer tokens | `python -I Scripts/prepare_eval_tokens.py --download-tokenizer` | `Numerical/ministral_answer_tokens.json` |
| Construct selection/design | `python -I Scripts/build_eval_set.py` | Frozen design/evaluation files; pre-collection step |
| LIMA state collection | `python -I Scripts/collect_states.py` | `States/lima/` |
| Fit/select/evaluate maps | `python -I Scripts/train_maps.py` | `Maps/lima/`; verified LIMA states |
| Freeze selected maps | Review/commit `Numerical/frozen_maps.json` | Already completed; not a training CLI flag |
| TriviaQA state collection | `python -I Scripts/collect_triviaqa.py` | `States/triviaqa/`; exact frozen maps |
| Primary Mode A | `python -I Scripts/stitch.py` | `Runs/stitching/mode_a/`; states and maps |
| Analyze main run | `python -I Scripts/analyze_stitching.py` | `Numerical/mode_a_analysis/`; full verification first |
| All successful-prompt plots | `python -I Scripts/plots.py --all-improved` | `Numerical/all_prompt_flips/`; full verification on first generation |

Training also accepts `--stage train` and `--stage evaluate` as execution controls. All map selection completes before official LIMA test evaluation.

### Mechanics pilots

Use separate fresh destinations and run each pilot only after its upstream artifacts are ready:

```bash
python -I Scripts/collect_states.py --limit 4 --out States/lima_pilot_4
python -I Scripts/train_maps.py --pilot --out Maps/lima_pilot
python -I Scripts/collect_triviaqa.py --limit 6 --out States/triviaqa_pilot_6
python -I Scripts/stitch.py --limit 2 --out Runs/stitching/pilot2
```

Inspect each pilot's checks before its corresponding full stage. Pilots are not scientific results, and their outcomes do not change the registered layer set, hypotheses, items or donors. A full job can be logged inside `tmux`:

```bash
python -I Scripts/stitch.py 2>&1 | tee /workspace/stitch_mode_a.log
```

### Resume behavior

Rerun the identical command after interruption. Completed records are checksum-verified instead of recomputed. Changed revisions, software, inputs, code or trial matrices refuse resume. Failed numerical checks stop the run rather than silently dropping prompts.

Collection loads one model at a time. Neural training saves alternating optimizer/RNG slots plus an atomic cursor; ridge resumes by source layer. Stitching saves one atomic map-target record. Never attach pilot `--limit` to a completed full-run output.

## Analysis and plot commands

After restoring the matching full artifacts, verify the completed analysis on CPU:

```powershell
python -I Scripts/analyze_stitching.py
```

Generate a fresh analysis directory under the same scientific plan:

```powershell
python -I Scripts/analyze_stitching.py --out Numerical/mode_a_analysis_rebuild
```

Existing completed results are not overwritten. If code/runtime/rendering bindings differ, use a fresh `--out`. The analysis implementation was written after collection following the already committed statistical plan; both confirmatory calculations were independently reproduced from raw records using NumPy.

Generate/verify all improved-prompt plots:

```powershell
python -I Scripts/plots.py --all-improved
```

Regenerate top-ten or all-improved renderings into new directories:

```powershell
python -I Scripts/plots.py --top 10 --out Numerical/top10_prompt_flips_rebuild
python -I Scripts/plots.py --all-improved --out Numerical/all_prompt_flips_rebuild
```

`--page-size` accepts 1–10 prompts. The original top-ten output keeps its original plotting-code binding; the script was later extended for all improved prompts. Changed code/options/versions require a new output directory. Outputs include PNG/SVG figures, CSV/JSON prompt details, hashes and a local HTML gallery.

## Tests and verification

Lightweight statistical, plot-selection/gallery and backup-sequencing tests use synthetic inputs, do not contact a pod and do not download models:

```powershell
python -I Tests/test_analyze_stitching.py
python -I Tests/test_plots.py
python -I Tests/test_backup_mode_a.py
```

Additional synthetic CPU integration tests need the relevant CPU-capable PyTorch/Transformers/NumPy/Matplotlib dependencies, without base-model checkpoint downloads:

```powershell
python -I Tests/test_collect_states.py
python -I Tests/test_train_maps.py
python -I Tests/test_collect_triviaqa.py
python -I Tests/test_stitch.py
```

These cover train-only statistics, learned mixing, ridge/primal agreement, interrupted optimization resume, checkpoint integrity, cached-step/hooks on tiny models, exact self identity, cache preservation and norm-matched random controls. Synthetic CPU checks do not replace validation on the actual checkpoints/GPU.

With original matching state/checkpoint artifacts restored, full CPU verifiers do not load the base LLM weights:

```bash
python -I Scripts/collect_states.py --verify-only
python -I Scripts/train_maps.py --verify-only
python -I Scripts/collect_triviaqa.py --verify-only
python -I Scripts/stitch.py --verify-only
```

Verification checks committed provenance, prompt keys/order, per-record and aggregate hashes, finite values, counts and scoring consistency. TriviaQA capture additionally checks native/raw greedy first-token reproduction and bit-identical capture/readout. Stitching enforces exact native self replacement, unchanged prefix caches and exact fresh unpatched logits.

## Artifacts and reproducibility

| Included in this branch | Kept outside Git |
|---|---|
| Source, tests, documentation and scientific history | Base-model weights and HF cache |
| Frozen inputs and split/audit provenance | `States/lima/` and `States/triviaqa/`, including per-prompt arrays/metadata |
| Greedy baseline records and Mode A JSON trials | Learned maps, normalization, ridge factors and optimizer `.pt` files |
| Map selection metadata, held-out metrics, tables and PNG/SVG figures | `Runs/stitching/mode_a/mapped/*.npy` |
| Bootstrap resamples, hashes and plotted-example manifests | Archives, environments, logs, runtime locks and credentials |

### Required full-replay artifacts

Restore the **original matching artifacts** into these locations:

| Location | Required contents |
|---|---|
| `States/lima/` | Both aggregate arrays, original per-prompt arrays/markers, keys, checks and manifests |
| `Maps/lima/` | Original `.pt` files referenced by the metadata/summary, including training checkpoints and the ridge bank |
| `States/triviaqa/` | Both model arrays, model-specific keys, per-prompt arrays/markers and manifests |
| `Runs/stitching/mode_a/mapped/` | Mapped arrays matching the committed markers |

Separate original backups are `lima_states.tar.gz`, `lima_maps.tar.gz`, `triviaqa_states.tar.gz` and a manifest-specific `stitch_mode_a_<prefix>.tar.gz` containing the full run/licenses. They are not included in Git, and this repository currently supplies no public download endpoint for them. Restore ignored artifacts without changing committed records/manifests, then run the verifiers. A missing checkpoint is not permission to substitute a new fit under an old checksum.

| Provenance | Identifier |
|---|---|
| Registration commit | `ccdcd67d0f90b8b63a076ef9a23cfa6a9e45565d` |
| LIMA collection manifest SHA256 | `9e4696b69b7f22ddfee9b8c3cea9c4b28b5a4503a861ae0cf2bf68ec8ea4e9e6` |
| Map training manifest SHA256 | `4b172822c051e9fbafb0ee12c5f954136347b076760f78fc3886993dc4dd0d6e` |
| TriviaQA collection manifest SHA256 | `9c3a9a7a29d2b427afec5f2a688d898ce0b972aa044b708d709681025bc5422d` |
| Mode A manifest SHA256 | `e5b1422713a9528a058c4767270b6d6a22f1e46ec4f5d7cbea498347934039f9` |

The root `.gitignore` is frozen by registration. Apply supplemental local exclusions after cloning:

```powershell
Get-Content -LiteralPath publication.gitignore | Add-Content -LiteralPath .git/info/exclude
```

This local exclude file is not published; its template is committed for collaborators. See [PUBLISHING.md](PUBLISHING.md). Keep full scientific history rather than rebasing/squashing registration into a different history.

Keep an off-pod backup before stopping/replacing a pod. [AUTO_BACKUP.md](AUTO_BACKUP.md) documents the laptop helper that waits for completion, verifies/downloads the archive, checks it locally, then requests stop. Its connection defaults reflect the original session; supply the appropriate `--destination`, `--port`, `--key` and `--project` for your pod. A backup receipt does not prove the console's final stopped state.

## Limitations and future work

- Wrong/shuffled donors can also produce hits; individual selected examples do not establish correct-donor-specific transfer.
- First-token success is narrower than full-answer accuracy. Losing the original correct first token likewise does not prove the complete answer became wrong.
- One training seed and one model pair were studied. Observed best layers/ridge cells are descriptive.
- The within-Ministral curve uses a different cohort and is contextual, not an upper bound.
- LIMA overlap screening was exact normalized text, not semantic deduplication.
- MATCHA mixes source layers; ridge supplies the recorded single-source-layer instrument.
- The optional secondary set is registered but not part of the completed main trial matrix.
- **Gemma-wrong → Ministral-correct corruption** is proposed follow-up work requiring its own frozen items, controls and metrics; no such results are claimed here.
- **Mode B difference transfer**, `h + map(Gemma right) − map(Gemma wrong)`, and the model direction **Ministral → Gemma** remain optional future work.

## Documentation, references and notices

The machine-readable contract is [design.json](Numerical/design.json), with exact items/donors in [eval_items.json](Numerical/eval_items.json). [PREREGISTRATION.md](PREREGISTRATION.md) explains the science. Historical operation guides include original bundle/deployment examples; the clone command in this README uses the GitHub branch.

| Guide | Scope |
|---|---|
| [AGENTS.md](AGENTS.md) | Invariants and current status |
| [COLLECTION.md](COLLECTION.md) | LIMA capture, shapes, pilots and checks |
| [TRAINING.md](TRAINING.md) | Map fitting, resume and held-out metrics |
| [TRIVIAQA_COLLECTION.md](TRIVIAQA_COLLECTION.md) | Fixed state key sets and reproduction checks |
| [STITCHING.md](STITCHING.md) | Mode A mechanics, controls and records |
| [ANALYSIS.md](ANALYSIS.md) | Statistical analysis and interpretation |
| [PLOTS.md](PLOTS.md) | Plot selection, legends, pages and exports |
| [AUTO_BACKUP.md](AUTO_BACKUP.md) | Verified backup/stop sequence |
| [PUBLISHING.md](PUBLISHING.md) | Publication and ignore-rule handling |

Scientific background:

- Sudakov et al., [Learning Cross-Model Activation Alignments with Explicit Many-to-Many Layer Maps](https://arxiv.org/abs/2610.09058), 2026. The many-to-many layer-map/shared feature-map approach motivates the local registered implementation.
- Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206), 2023. Here the dataset supplies prompts for activation alignment; LIMA language-model fine-tuning is not reproduced.
- Zhang and Nanda, [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042), ICLR 2024.
- Oozeer et al., [Activation Space Interventions Can Be Transferred Between Large Language Models](https://arxiv.org/abs/2503.04429), ICML 2025.
- Zhang and Xin, [A Negative Result on Cross-Model Activation Transfer in a Pythia Multi-Hop Setting](https://arxiv.org/abs/2606.03280), 2026. A separate setting illustrating why reconstruction and downstream intervention utility need separate evaluation.

Keep the [dataset notices](licenses/) with every copy: [LIMA notice](licenses/LIMA-README.md) and [TriviaQA notice](licenses/TriviaQA-LICENSE). Model weights are obtained separately under their repository access terms. Dataset notices do not establish a license for all project code.
