# DoLa with causally chosen contrast layers

Gemma 3 1B IT · TriviaQA · 2,000 questions × 6 wordings

This is the model-team part of the CSCI 544 project *Where Does Truth Emerge?* The team asks:
**does the layer where correct-answer support rises most predict where activation patching
changes the answer?** This repository answers it from the decoding side. It runs DoLa
(contrastive layer decoding) with the contrast layer chosen in different ways:

- from the team's activation-patching results (**causal**)
- from the logit lens (**lens-rise**)
- by tuning accuracy (**best**, the DoLa paper's static variant)
- by DoLa's own per-token divergence rule (**dynamic**)
- at random (**control**)

Every arm is compared against plain greedy decoding on the same GPU.

## Results at a glance

Test half: 131 questions, 786 prompts; own greedy 392 correct. Harm set: 152 always-correct
questions, 912 prompts; own greedy 910 correct. Intervals are 95% bootstrap intervals over
questions.

| Arm (contrast layer) | Test: change vs greedy | Harm set: change vs greedy |
|---|---|---|
| fixed best (9) | −3.56 pp [−6.74, −0.64] | −5.15 pp [−7.68, −3.07] |
| **fixed causal (15)** | **−4.58 pp** [−7.51, −1.40] | −7.24 pp [−10.20, −4.71] |
| dynamic (bucket 8–13) | −5.22 pp [−8.65, −1.91] | −5.37 pp [−8.11, −3.18] |
| random (2–25, per question) | −7.25 pp [−10.18, −4.20] | −6.80 pp [−9.43, −4.39] |
| **fixed lens-rise (24)** | **−10.69 pp** [−13.74, −7.51] | −9.32 pp [−12.50, −6.58] |
| noise floor (another GPU's greedy) | −0.89 pp [−2.16, +0.38] | +0.22 pp [+0.00, +0.55] |

1. **DoLa lowers exact match for this model on every layer and in every bucket.** Every arm's
   interval excludes 0; the noise floor's includes it. Answers break more often than they get
   fixed, and length isn't the cause: no answer reached the 48-token limit.
2. **The two layer signals disagree.** Patching's repair jump peaks at step **15→16**
   (+2.47 logits). The logit-lens correct-vs-wrong gap peaks at **24→25** (+1.16 on the tuning
   half, +1.34 on the test half).
3. **As a contrast layer, the patching layer is much better than the lens layer.**
   - Causal beats lens-rise by **+6.11 pp** [+3.18, +9.16] on test.
   - Lens-rise is **worse than random** (−3.44 pp [−6.62, −0.38]).
   - Causal vs random (+2.67 [−0.64, +5.85]) and causal vs best (−1.02 [−3.94, +1.91]) are not
     resolved.
   - On the harm set, causal breaks more answers than best (−2.08 [−3.95, −0.33]).
4. **The lens explains DoLa's choices pair by pair.**
   - For a correct/wrong token pair, DoLa's score difference equals
     *final-layer margin − layer-M margin*.
   - On pairs that share no answer prefix, this predicts DoLa's first token with **0
     violations**.
   - Wrong answers whose margin rises after M get fixed **48–62%** of the time; the others
     **0–1%**.
   - Most breaks come from DoLa promoting a third token.

![Where support rises](Runs/figures/fig1_where_support_rises.png)
![Test results](Runs/figures/fig3_test_results.png)

Other figures:
- `fig2_tuning_sweep`: exact match by contrast layer
- `fig4_lens_predicts_flips`: pair-level prediction vs outcome
- `fig5_dynamic_layers`: dynamic DoLa mostly picks the lowest layer of its bucket

All are in `Runs/figures/`, as PNG and PDF.

## What was done

1. **Question sets** (`Scripts/split.py` → `Numerical/split.json`)
   - The team's Gemma greedy run labels each question as **mixed** (429), **always correct**
     (152) or **always wrong** (1,419) across its 6 wordings.
   - The **263 mixed questions with patching pairs** (1,659 correct/wrong pairs) are split by
     question, stratified by how many wordings were correct, with seed 42:
     - **tuning:** 132 questions, 827 pairs, 792 prompts
     - **test:** 131 questions, 832 pairs, 786 prompts
   - Every layer choice uses tuning only. Test and the harm set are run once.
2. **Baseline** (`Scripts/generate.py --arm greedy`)
   - Own greedy on the mixed set: **1,246/2,574** (48.4%). The team's L4 run got 1,237.
   - Agreement with that run: **92.6%** of answer texts, **97.0%** of correctness labels.
   - All comparisons use own greedy on the same pod. A repeat run reproduced it token for token
     (60/60).
3. **Layer choices** (rules written in `Numerical/chosen_layers.json` before the sweep)
   - **causal = 15:** the largest repair jump in the team's patching tables (tuning questions),
     M = L* − 1. Runner-up step 13→14 at +2.37.
   - **lens-rise = 24:** the largest rise of the correct-minus-wrong logit-lens gap over 744/827
     tuning pairs that reproduce on this GPU (`Scripts/lens_rise.py`).
   - **best = 9:** the highest tuning exact match among fixed layers 2–25 (359/792).
   - **dynamic = bucket 8–13:** the best of 2–7, 8–13, 14–19 and 20–25 (348/792).
   - **random:** one layer per question drawn from 2–25 (seed 42).
4. **Test runs and evaluation**
   - `Scripts/evaluate.py --stage compare`: each arm vs own greedy.
   - `Scripts/analysis.py`: paired arm-vs-arm intervals, and the question- and pair-level
     layer analysis.
   - `Scripts/plots.py`: the figures.

## Repository layout

```
data/                  frozen questions and paraphrases (from the team repo)
Numerical/             reference Gemma tables from the team repo, plus this study's split and layer choices
  answers.csv, answer_question_metrics.json, pair_selection.json,
  mechanistic_adjacent_question_means.csv, experiment_settings.json   (reference, unchanged)
  split.json, chosen_layers.json                                       (this study)
Scripts/
  config.py            every command-line option, defined once
  load_model.py        pinned model loading, checks, prompt building, layer capture and readout
  scoring.py           exact-match scoring (identical labels to the reference runs)
  split.py             tuning/test split
  generate.py          shared generation engine and sanity checks (--check)
  arms/                one file per decoding arm: greedy, dola_fixed, dola_dynamic, dola_random,
                       plus dola_common (the DoLa contrast, plausibility mask, divergence)
  lens_rise.py         logit-lens rise layer from correct/wrong pairs
  evaluate.py          --stage select (fill chosen_layers.json), --stage compare (final tables)
  analysis.py          paired comparisons and layer analysis
  plots.py             figures
Runs/                  all results (see Outputs)
Runs_rtx2000_old/      earlier runs on RTX 2000 Ada pods (not used in any comparison)
requirements.txt       pinned environment
```

## Setup (Linux, NVIDIA GPU with BF16, driver 580 or newer)

```bash
python -m venv /workspace/venv && source /workspace/venv/bin/activate
pip uninstall -y torchvision torchaudio flash-attn xformers kernels   # only if preinstalled
pip install -r requirements.txt
export HF_HOME=/workspace/hf
hf auth login            # accept the Gemma license on its Hugging Face page first
python Scripts/load_model.py
```

`load_model.py` must print `OK`. It checks:
- the pinned revision, versions, chat template and stop tokens
- that reading out the final layer reproduces the model's logits exactly

It stops if a pinned version differs. `--allow-version-mismatch` turns that into a warning.

**On RunPod, keep everything under `/workspace`;** other paths are wiped when a pod stops.
Activate the venv in every new shell or `tmux` window, or put the three setup lines in a file
and `source` it.

## Reproduce

Run from the repository root, inside `tmux`. Times are for an RTX PRO 6000 MIG slice.

```bash
python Scripts/split.py                                                # frozen split (no GPU)
python Scripts/generate.py --check --set tuning --limit 60             # must print CHECKS PASSED
python Scripts/generate.py --arm greedy --set mixed                    # ~4 min
python Scripts/generate.py --arm greedy --set always_correct           # ~1 min

# tuning sweep, ~45 min
for L in $(seq 2 25); do python Scripts/generate.py --arm dola-fixed --layer $L --set tuning; done
for B in 2-7 8-13 14-19 20-25; do python Scripts/generate.py --arm dola-dynamic --bucket $B --set tuning; done
python Scripts/lens_rise.py --set tuning
python Scripts/evaluate.py --stage select                              # fills chosen_layers.json; commit it

# test runs, ~15 min
for SET in test always_correct; do
  for L in 9 15 24; do python Scripts/generate.py --arm dola-fixed --layer $L --set $SET; done
  python Scripts/generate.py --arm dola-dynamic --bucket 8-13 --set $SET
  python Scripts/generate.py --arm dola-random --set $SET
done
python Scripts/lens_rise.py --set test                                 # for the per-question analysis
python Scripts/evaluate.py --stage compare --set test
python Scripts/evaluate.py --stage compare --set always_correct
python Scripts/analysis.py                                             # no GPU
python Scripts/plots.py                                                # no GPU; needs matplotlib
```

Add `--local-files-only` to GPU commands once the model is cached, to skip the Hub check.

## Protocol details

| Item | Value |
|---|---|
| Model | `google/gemma-3-1b-it`, revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`; BF16, eager attention, 26 layers, tied embeddings |
| Prompt | the reference chat template (sha256 `7de1c58e…`), with the system instruction "Answer the trivia question with only the short answer. Do not explain." |
| Decoding | prefill all but the last prompt token, then one token per step; at most 48 new tokens; stop on 1 or 106 |
| Greedy | argmax of the native-BF16 log-softmax of the final logits (the reference rule) |
| DoLa | layer readout = final norm + tied output head (logit lens), log-softmax in float32 |
| DoLa plausibility | tokens with q_N ≥ α · max q_N, α = 0.1 |
| DoLa score | log q_N − log q_M |
| DoLa dynamic | per step, the bucket layer with the largest Jensen–Shannon divergence from the final layer |
| Repetition penalty | none, in every arm including greedy |
| Layer numbering | 1-based; layer L = output of decoder block L, before the final norm |
| Scoring | strict normalized exact match against the canonical answer, aliases and normalized aliases. Punctuation is deleted (not replaced), articles removed, whole-string equality. |

## Reproducibility notes

- **Results depend on the GPU.**
  - Two RTX 2000 Ada pods with identical software gave 1,235 and 1,240 correct on the mixed
    set. The Blackwell pod gave 1,246.
  - All compared runs therefore come from one pod.
  - `run_manifest.json` records the device, versions and code hashes, and **refuses to resume**
    a run folder when any of them changed. This is how a layer-15 tuning folder made on a
    different GPU was caught; it was moved to `Runs/_smoke/` and rerun.
- **Within one pod, runs are deterministic.**
- **The selection was run twice.** The first `select` ran while the layer-15 tuning run was
  incomplete and was redone after completing it. The script now refuses an incomplete sweep.
- **Don't rerun a finished run with `--limit`.** It rewrites `summary.json` and
  `responses.jsonl` from the limited prompts. The records are kept, but resuming needs
  unchanged code.

## Outputs (`Runs/`)

| Path | Contents |
|---|---|
| `<arm>/<set>/` | Per run: `responses.jsonl`, `summary.json`, `run_manifest.json`, `differs_from_reference.jsonl` |
| | `responses.jsonl` holds every prompt's text, tokens, score and DoLa step log |
| | `summary.json` holds exact match, stop reasons and DoLa step statistics |
| | `run_manifest.json` holds settings, versions, GPU and hashes |
| `greedy/{mixed,always_correct}` | the baseline |
| `greedy_repeat/` | the determinism check |
| `lens_rise/{tuning,test}/` | `pairs.jsonl` (per-pair margins at all 26 layers), `per_question.json`, `summary.json` |
| `selection/tuning_sweep.csv` | the full tuning sweep |
| `evaluation/<set>/comparison.{csv,json}` | final arm-vs-greedy tables |
| `analysis/` | `paired_<set>.csv`, `layer_questions.csv`, `layer_pairs.csv`, `analysis.json` |
| `figures/` | figures 1–5 (PNG and PDF) |
| `env/`, `logs/` | `nvidia-smi`, `pip freeze`, console logs |

## Limitations

- **Scope:** one model, one dataset, and strict exact match only. An answer missing from the
  alias list counts as wrong.
- **Patching pairs:** the patching labels are first-divergent-token flips at the pair's
  position, not whole-answer correctness.
- **The question sets are near-ties by construction.** The mixed questions are where small
  perturbations flip answers. The random arm and the noise floor are the controls for this.
- **Logit-lens values grow toward the final layers,** which may favour late peaks in the
  lens-rise signal. A scale-free check (rank or probability) was not run.
- **DoLa settings:** α was fixed at 0.1 and no repetition penalty was used. Other settings were
  not explored.
- **Exploratory findings:** the question-level layer analysis is underpowered and exploratory.
  Only the random arm shows a borderline effect (+6.05 pp [+0.04, +12.43]).

## Attribution and licenses

- **TriviaQA:** Joshi, Choi, Weld and Zettlemoyer, ACL 2017. Apache-2.0. The questions and
  aliases in `data/` are unchanged from the team repo. Keep the TriviaQA license from the team
  repo (`licenses/TriviaQA-LICENSE`) with any copy of this repository.
- **Paraphrases, the reference Gemma answers and the activation-patching tables** come from the
  team's `hallucination-patcher` repository (`reference/answer_eval_gemma3_1b_2000_20261022`).
- **Gemma 3:** model weights are downloaded at run time under Google's Gemma terms of use. No
  weights are included here.
- **DoLa:** Chuang et al., *DoLa: Decoding by Contrasting Layers Improves Factuality in Large
  Language Models*, ICLR 2024.
