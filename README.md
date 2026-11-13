# DoLa and activation patching on Ministral 3 3B Instruct

This repository asks whether the layer where correct-answer support rises most predicts where
activation patching changes the final answer, and whether either signal picks a good contrast
layer for DoLa (Chuang et al., ICLR 2024). It runs the full pipeline on
**Ministral 3 3B Instruct 2512 (BF16)**:

1. greedy answers to 12,000 TriviaQA prompts (2,000 questions × 6 wordings)
2. correct/wrong answer pairs, chosen by fixed automatic rules
3. activation patching at every layer, with no-op and unrelated-donor controls
4. a logit-lens "gap rise" layer
5. DoLa with the contrast layer chosen five ways (patching peak, lens peak, best on tuning,
   DoLa's dynamic rule, random), compared with greedy on the same GPU

The model has 26 decoder layers, like Gemma 3 1B IT on the `dola-study` branch, so layer numbers
can be compared directly between the two studies. `scoring.py`, `arms/`, `lens_rise.py`,
`evaluate.py` and `analysis.py` are byte-identical to that branch; `config.py`, `load_model.py`,
`generate.py`, `split.py` and `plots.py` are adapted (`sha256sum -c` against
`COPIED_FROM_GEMMA.sha256` lists which).

## Model and settings

| | |
|---|---|
| Checkpoint | `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `b6d637bef2393152b3da2b2fde72eecdee30557e` |
| Loaded as | `Ministral3ForCausalLM`, text decoder only (checkpoint keys `language_model.*` remapped; vision tower not loaded) |
| Architecture | 26 layers, hidden size 3072, tied embeddings, full attention, no logit softcapping |
| Tokenizer | `AutoTokenizer(..., fix_mistral_regex=True)`; matches `mistral-common` (`tekken.json`) on all 12,000 prompts. The tokenizer as shipped splits `[/INST]` and matches on none. |
| Prompt | system message "Answer the trivia question with only the short answer. Do not explain." → `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST]question[/INST]` |
| Chat template sha256 | `0701cfbdc2b7d44fdbad104dff604faee4b0543e8247624568777fe465746f9b` |
| Decoding | BF16, eager attention, deterministic CUDA ops, TF32 off; prefill `prompt[:-1]`, then single-token cached steps; at most 48 new tokens; stop ID 2 (`</s>`); no repetition penalty |
| Readout | `lm_head(final_norm(h_L))`, log-softmax in float32; per-layer states from forward hooks |
| Scoring | strict normalized exact match (`scoring.py`) |
| Statistics | question-level bootstrap, 2,000 draws, seed 42, same resamples for every arm |
| Environment | `requirements.txt` (torch 2.14.1+cu130, transformers 5.20.0, huggingface-hub 2.2.0) |
| GPU | every run in `Runs/` comes from one RTX 4000 Ada pod |

## Layout

```
data/                 TriviaQA questions, paraphrases, quality flags (read-only)
  team_review_exclusions.json   question groups excluded by the team's Gemma review (rule A3)
Numerical/            reference tables for this model
  answers.csv, answer_question_metrics.json, experiment_settings.json   from export_greedy.py
  pair_selection.json, pair_spotcheck.csv                              from pairs.py
  mechanistic_adjacent_question_means.csv                              from patch_analysis.py
  split.json                                                           from split.py
  chosen_layers.json                                                   selection rules and chosen layers
Scripts/
  config.py           every command-line option (Config dataclass + argument sections)
  load_model.py       pinned loading, validation, prompt_ids, prefill/step, hook capture, readout, self_check
  check_ministral.py, check_ministral_2.py   one-off checks of the checkpoint, load path and tokenizer
  generate.py         generation engine for every arm; resumable; run manifest guard; --check
  arms/               greedy, dola_fixed, dola_dynamic, dola_random (+ dola_common)
  scoring.py          strict normalized exact match (standard library)
  export_greedy.py    full greedy run -> answers.csv, answer_question_metrics.json, experiment_settings.json
  pairs.py            correct/wrong pairs and unrelated donors (standard library)
  patch.py            activation patching, 6 conditions x 26 layers; resumable; exact checks
  patch_analysis.py   adjacent jumps, peaks, hit rates, controls (standard library)
  split.py            stratified tuning/test split (standard library)
  lens_rise.py        logit-lens gap rise per layer -> lens-rise layer
  evaluate.py         --stage select (fills chosen_layers.json) / --stage compare (arm vs own greedy)
  analysis.py         paired arm-vs-arm bootstrap; question- and pair-level layer analysis
  plots.py            figures 1-7 (matplotlib)
Runs/                 run outputs (per-prompt records/ are not tracked; responses.jsonl holds the same rows)
licenses/             TriviaQA license
COPIED_FROM_GEMMA.sha256   hashes of the files taken from the Gemma branch
```

## Setup

GPU steps run on a Linux machine with an NVIDIA GPU that supports BF16. On RunPod, keep everything
under `/workspace`.

```bash
python3 -m venv /workspace/venv
source /workspace/venv/bin/activate && export HF_HOME=/workspace/hf
pip uninstall -y torchvision torchaudio flash-attn xformers kernels   # pod images ship builds for another torch
pip install -r requirements.txt
hf auth login                                                          # the model repo is not gated
python -I Scripts/load_model.py                                        # must end with "OK"
```

`load_model.py` checks the pinned revision, package versions, chat template, stop IDs, layer count,
tied embeddings, that `[/INST]` is a single token, and that reading out layer 26 reproduces the
model's logits exactly. It stops if a pinned version differs (`--allow-version-mismatch` warns
instead). `split.py`, `pairs.py`, `patch_analysis.py`, `evaluate.py` and `analysis.py` use only the
standard library; `plots.py` needs matplotlib.

Run long GPU jobs inside `tmux`, and use `set -o pipefail` (not `set -e` at an interactive prompt)
when piping into `tee`.

## Pipeline

Commands run from the repository root. Defaults write to `Numerical/` and `Runs/`.

| # | Step | Command | Where | Output |
|---|---|---|---|---|
| 1 | Greedy, all prompts | `python -I Scripts/generate.py --arm greedy --set all` | GPU, ~35 min | `Runs/greedy/all/` |
| 2 | Reference tables | `python -I Scripts/export_greedy.py` | GPU machine | `Numerical/answers.csv`, `answer_question_metrics.json`, `experiment_settings.json` |
| 3 | Pairs | `python -I Scripts/pairs.py` | any | `Numerical/pair_selection.json`, `pair_spotcheck.csv` |
| 4 | Patching pilot | `python -I Scripts/patch.py --limit 10 --out Runs/patching/pilot10` | GPU | timing and checks |
| 5 | Patching | `python -I Scripts/patch.py` | GPU, ~4.2 h | `Runs/patching/all/` |
| 6 | Split | `python -I Scripts/split.py` | any | `Numerical/split.json` |
| 7 | Patching analysis | `python Scripts/patch_analysis.py` | any | `Numerical/mechanistic_adjacent_question_means.csv`, `Runs/patching/all/analysis.json` |
| 8 | Lens-rise layer | `python -I Scripts/lens_rise.py --set tuning` | GPU, ~3 min | `Runs/lens_rise/tuning/` |
| 9 | DoLa checks | `python -I Scripts/generate.py --check --set tuning --limit 30` | GPU | must print `CHECKS PASSED` |
| 10 | Tuning sweep | `generate.py --arm dola-fixed --layer L --set tuning` for L = 2..25; `--arm dola-dynamic --bucket B` for B in 2-7, 8-13, 14-19, 20-25 | GPU, ~3 h | `Runs/dola-*/tuning/` |
| 11 | Select | `python -I Scripts/evaluate.py --stage select` | any | `Numerical/chosen_layers.json`, `Runs/selection/tuning_sweep.csv` |
| 12 | Test and harm set | the five chosen arms with `--set test` and `--set always_correct` | GPU, ~1.3 h | `Runs/dola-*/{test,always_correct}/` |
| 13 | Lens on test | `python -I Scripts/lens_rise.py --set test` | GPU | `Runs/lens_rise/test/` (used by `analysis.py`) |
| 14 | Compare | `python Scripts/evaluate.py --stage compare --set test` (and `--set always_correct`) | any | `Runs/evaluation/<set>/` |
| 15 | Analysis | `python Scripts/analysis.py` | any | `Runs/analysis/` |
| 16 | Figures | `python Scripts/plots.py` | any | `Runs/figures/` |

Every GPU script writes a per-item record atomically and a `run_manifest.json` with the model,
revision, settings, device, package versions and the sha256 of its inputs and code. Rerunning the
same command resumes; a folder whose manifest differs is refused. Never rerun a finished run with
`--limit`; pilots use their own `--out`.

### Pair selection (`pairs.py`)

Only mixed questions (1-5 of 6 wordings correct) give pairs. Rules, each recorded with a reason
in `pair_selection.json`:

- **A. Groups:** A1 `source_issues` in `data/quality_flags.json`; A2 the scoring-sensitive question
  `sfq_13685`; A3 the groups in `data/team_review_exclusions.json`.
- **B. Responses:** B1 at the 48-token limit; B2 empty after normalization; B3 a line break or more
  than 8 words.
- **C. Pairs:** C1 the wrong answer contains an accepted answer form; C2 one normalized answer
  contains the other as whole words; C3 no divergent token, or a stop token at the divergence.

Every remaining correct × wrong pair within a question is kept. `shared_prefix_ids` is the longest
common prefix of the two answers' token IDs; `correct_token_id` and `wrong_token_id` are the next
tokens. Each pair gets an unrelated donor: a seeded choice (seed 42) among the five prompts nearest
in length to the wrong prompt, from always-correct, unflagged questions with a different canonical
answer. `pair_spotcheck.csv` holds 30 random pairs (seed 42) labelled for whether the two answers
are a real contrast.

### Activation patching (`patch.py`)

Each pair has three contexts, each the prompt plus `shared_prefix_ids`, built like generation:
**C** (correct wording), **W** (wrong wording) and **U** (unrelated donor). At the last context
token, a forward hook on decoder block L replaces the block's output with the donor's block-L
output at the donor's last context token. One layer per trial; the target keeps its own cache for
earlier positions; weights never change.

| Condition | Target ← donor | Hit |
|---|---|---|
| `repair` | W ← C | top token = correct token |
| `reverse` | C ← W | top token = wrong token |
| `noop_wrong`, `noop_correct` | W ← W, C ← C | top token unchanged |
| `unrelated_wrong`, `unrelated_correct` | W ← U, C ← U | correct / wrong token |

Per trial it records the float32 margin `logit(c) - logit(w)`, the top token and the hit. Checks
(a failure stops the run): no-op logits equal the unpatched logits exactly over the full
vocabulary at every layer; patching at layer 26 reproduces the donor's logits exactly; the target
caches are bit-identical after all trials. Pairs whose unpatched top tokens do not reproduce on the
GPU are dropped with a reason.

`patch_analysis.py` computes adjacent jumps (margin at L minus margin at L-1, steps 1→2 to
24→25), averages within question and then across questions, and reports peaks, question-balanced
hit rates per layer, and the controls `repair - unrelated_wrong` and `reverse - unrelated_correct`
with bootstrap intervals.

### Layer selection (`Numerical/chosen_layers.json`)

Selection uses the tuning half only (`split.json`, stratified by difficulty, seed 42).

- **fixed causal:** largest mean repair jump on tuning questions; M = L* - 1; ties → higher layer
- **fixed lens-rise:** largest mean logit-lens gap rise over L = 2..25; M = L* - 1
- **fixed best:** highest tuning exact match among layers 2..25; ties → higher layer
- **dynamic:** highest tuning exact match among buckets 2-7, 8-13, 14-19, 20-25; ties → the later bucket
- **random:** one layer per question from 2..25, seed 42

`Runs/chosen_layers_before_test.json` and its sha256 record the chosen layers before any test run.
The test half and the harm set (always-correct questions) are run once, after selection.

## Figures (`plots.py`)

| File | Content |
|---|---|
| `fig1_where_support_rises` | mean repair jump per step vs logit-lens gap rise per step (tuning) |
| `fig2_tuning_sweep` | tuning exact match by contrast layer and dynamic bucket, with greedy |
| `fig3_test_results` | change vs own greedy with 95% intervals, test half and harm set |
| `fig4_lens_predicts_flips` | whole-answer fix and break rates by the pair-level lens prediction |
| `fig5_dynamic_layers` | layers picked by dynamic DoLa inside each bucket |
| `fig6_patching_controls` | patching hit rate per layer, real donor vs unrelated donor |
| `fig7_question_heatmaps/` | per-question repair and reverse jumps (11 pages, one PDF, an overview sorted by peak step) |

## Differences from the Gemma branch

- Eligibility uses the automatic rules above instead of a manual review; the spot check in
  `pair_spotcheck.csv` was labelled with model assistance.
- The patching tables are produced here (`patch.py`), not taken from reference files.
- `Numerical/answers.csv` is this GPU's own greedy run, so the comparison tables have no
  other-GPU noise-floor row.

## Attribution and licenses

- **TriviaQA:** Joshi, Choi, Weld and Zettlemoyer, *TriviaQA: A Large Scale Distantly Supervised
  Challenge Dataset for Reading Comprehension*, ACL 2017. Apache-2.0; the license is in
  `licenses/TriviaQA-LICENSE` and must stay with any copy of this repository.
- **Paraphrases, quality flags and review exclusions** in `data/` come from the team's
  `hallucination-patcher` repository and are used unchanged.
- **Ministral 3 3B Instruct 2512:** Mistral AI, Apache-2.0. Weights are downloaded at run time;
  none are included here.
- **DoLa:** Chuang, Xie, Luo, Kim, Glass and He, *DoLa: Decoding by Contrasting Layers Improves
  Factuality in Large Language Models*, ICLR 2024.
- **Software:** PyTorch, Hugging Face Transformers and Hub, mistral-common and matplotlib, under
  their own licenses (versions in `requirements.txt`).
