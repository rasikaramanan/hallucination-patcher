# AGENTS.md

Guide for coding agents working in this folder. Read it fully before editing code or proposing
commands. It describes the goal, what exists, the agreed design, the invariants, and the next steps.

## 1. What this is

Subhraneel's cross-model activation patching study, part of the CSCI 544 (Group 33) project
*Where Does Truth Emerge?* It follows two finished studies:

- **Gemma 3 1B IT DoLa study** (`../workflow`, branch `dola-study`): DoLa contrast layers chosen by
  the team's patching peak (15→16), the logit-lens peak (24→25), best on tuning, dynamic, random.
- **Ministral 3 3B study** (`../Mistral_Study`, branch `mistral-study`): own greedy, pair selection,
  activation patching, lens rise and DoLa on Ministral, one pipeline, one GPU.

**Question here:** when Gemma answers a prompt correctly and Ministral answers the *same prompt*
wrongly, can Gemma's last-token hidden state, translated into Ministral's activation space with a
learned map, fix Ministral's answer when stitched in at one layer? Which Gemma layers correspond to
which Ministral layers, and does the best stitching depth line up with the two models' patching peaks?

## 2. Status

- `Scripts/load_models.py`: written (profiles for both models, validate, prompt_ids, prefill/step,
  hooks, readout, `last_token_states()`, `self_check`). User reports both models validated on
  the RTX 4000 Ada pod. TriviaQA cap remains 1,024; explicit dataset="lima" permits 2,048.
- `Inputs/`: frozen copies of the results this study reads (see section 4); hashes in
  `Inputs/SOURCES.sha256`.
- `Scripts/scoring.py`: byte-identical copy of the frozen scorer. Do not change it.
- `Scripts/gemma_greedy.py`: resumable 12,000-prompt Gemma generation for this pod, with
  native-BF16 greedy selection, the frozen scorer, atomic per-prompt records, manifest-bound
  resume, separate pilot outputs, and first-token raw-argmax diagnostics. Completed on pod and
  backed up locally: 2,162/12,000 strict correct (18.0167%), 8 at token limit, zero first-token
  raw-argmax mismatches. All per-item records, source prompts, manifest/code hashes, and scores
  independently verified locally. Same-prompt Gemma-right/Ministral-wrong: 493 prompts / 229 q.
- `Scripts/prepare_eval_tokens.py`: tokenizer-only helper for the secondary set's correct
  answer tokens in Ministral vocabulary. Completed on the replacement RTX 4000 Ada pod;
  all 2,162 Gemma-correct texts are bound to the original completed greedy run and pinned
  Ministral tokenizer. Tokenizer files only were downloaded on the fresh pod.
- `Scripts/reference_from_mistral_study/`: `patch.py`, `generate.py`, `pairs.py` for reuse of patterns
  (resumable records, manifests, hooks, exact checks). Reference only; not imported.
- `Scripts/audit_lima.py`: tokenizer-only audit completed on the pod. LIMA revision
  `68958e98267f5fb4a52a03ebcdae4ae59213fa7c`: 1,030 train conversations, 300 test prompts;
  longest rendered first-user prompt is 1,714 tokens across either tokenizer.
- `Scripts/prepare_lima.py`: prepares split IDs, prompt records, provenance, and duplicate/overlap
  reports from raw LIMA plus the audit. Initial pod output found one train/test duplicate and
  no normalized exact-text overlaps with TriviaQA. User approved excluding only train:547,
  retaining test:83 and every other split assignment: 926 train / 103 validation / 300 test.
  Updated script writes Numerical/lima_prepared_v2; earlier output and raw data stay unchanged.
  Preparation completed before activation collection.
- `Scripts/build_eval_set.py` and `Scripts/study_design.py`: deterministic stdlib-only item
  builder and explicit protocol. Numerical/eval_items.json contains 133 primary prompts / 77 q,
  234 optional secondary prompts / 115 q, and 500 no-op prompts / 275 q, with fixed donors,
  target token IDs, exclusions, and required state keys. Numerical/design.json binds the
  inputs, code, and evaluation file. PREREGISTRATION.md explains the registered design.
- LIMA raw data, audit, and prepared v2 splits restored from the project backup and validated
  locally; splits and prepared prompt records reproduce exactly. Raw Inputs/data and finished
  runs remain unchanged. Requirements differ from their original copied-source hash only by
  the documented optional-dependency removal and command-comment correction.
- The pre-registration takes effect with the first commit containing the design/evaluation
  files and their bound sources. Run `python -I Scripts/check_preregistration.py` before
  collection. No activation dataset, maps, or stitching results existed at registration.
- Pre-registration committed as `ccdcd67d0f90b8b63a076ef9a23cfa6a9e45565d`; the committed
  verifier passes. Scripts/collect_states.py now implements LIMA collection for both models,
  using frozen loader functions, an explicit longest-prompt pilot, one model at a time,
  per-item exact-logit/readout checks, checksummed atomic records, shared key order, and
  manifest-bound resume. Eight CPU integration tests pass; the user completed full collection
  on the pod, backed it up locally, and local `--verify-only` passed for all 1,329 records per
  model and their aggregates. Split 926/103/300, all exact checks passed, zero raw/native
  greedy mismatches. Maximum BF16-to-FP16 error: Gemma 0, Ministral 2.9802322387695312e-08.
  Collection manifest SHA256: 9e4696b69b7f22ddfee9b8c3cea9c4b28b5a4503a861ae0cf2bf68ec8ea4e9e6.
  See COLLECTION.md. Do not modify the frozen
  design or its bound source files to deploy the collector; use the committed snapshot.
- Scripts/map_models.py and Scripts/train_maps.py implement the registered MATCHA/same-layer
  sweep, train-only normalization, factorized closed-form ridge, validation-only selection,
  held-out metrics and plots, manifest binding, and epoch/source-layer resume. Nine synthetic
  CPU tests pass, including bitwise resume equivalence and agreement of ridge with a primal
  solve. Production fitting and official 300-prompt held-out evaluation completed on the pod;
  the full Maps/lima/ backup was extracted and independently verified locally. Validation-only
  selections remain MATCHA T1/lr0.001 epoch 27 and same-layer lr0.001 epoch 31. Default
  full output Maps/lima/. See TRAINING.md for deployment, pilot, full run, and backup.
- Numerical/frozen_maps.json binds those unchanged validation-selected checkpoints, the
  normalizer, and registered ridge inference artifacts before TriviaQA collection/stitching.
  Scripts/collect_triviaqa.py implements model-specific key sets (Gemma 902, Ministral 736),
  all 26 block outputs at the last prompt token, exact frozen prompt-ID and first-token checks,
  capture/readout equality, atomic checksummed records, and manifest-bound resume. Seven
  synthetic CPU tests pass. Full TriviaQA collection completed and the local backup passed
  `--verify-only`: all 902 Gemma and 736 Ministral prompts reproduced, zero first-token
  mismatches, all exact capture/readout checks passed. Collection manifest SHA256:
  9c3a9a7a29d2b427afec5f2a688d898ce0b972aa044b708d709681025bc5422d.
  See TRIVIAQA_COLLECTION.md.
- Scripts/stitch.py implements Mode A full replacement, all registered controls/maps/layers,
  exact native self and cache/fresh-baseline checks, fixed norm-matched random directions,
  mapped-vector caching, checksummed atomic records, and manifest-bound resume. Nine synthetic
  CPU tests pass. Default is primary plus no-op targets; secondary requires an explicit
  separate output. See STITCHING.md. The full Mode A run completed on the RTX 4000 Ada;
  all 633 targets / 5,064 records / 100,190 trials were backed up locally and passed the
  frozen CPU verifier. Run manifest SHA256:
  e5b1422713a9528a058c4767270b6d6a22f1e46ec4f5d7cbea498347934039f9.
- Scripts/backup_mode_a_when_done.py waits from the laptop, verifies and downloads the
  completed main run with licenses, validates the local archive, then requests pod stop.
  It recovers missing noninteractive-SSH pod variables without printing credentials.
  Ten local tests pass; the local receipt confirms backup, not the console's stop state.
  See AUTO_BACKUP.md. The verified archive is under Backups/mode_a_e5b1422713a9/.
- Scripts/analyze_stitching.py implements the registered equal-question statistics and
  common question-bootstrap resamples (2,000 draws, seed 42); five statistical tests pass.
  Main analysis completed under Numerical/mode_a_analysis/, including all controls,
  no-op survival, margins, winner shares, norm diagnostics and six PNG/SVG figures.
  Both confirmatory contrasts were independently checked using NumPy. MATCHA correct
  donor hit rate averaged across layers 1-25: 13.13%; correct-minus-wrong +0.71 percentage
  points (nominal 95% CI -0.53 to 2.01), correct-minus-shuffled +0.92 (-0.93 to 2.94).
  Neither interval excludes zero. Best MATCHA target layer 18 (28.35%) is descriptive.
  No-op first-token survival averages 83.40%. See ANALYSIS.md and the generated report.
  Analysis code was implemented after collection, following the frozen statistical plan;
  no maps, populations, targets, intervention conditions or layer choices were changed.
- Scripts/plots.py creates the user-requested exploratory top-10 prompt plots from the
  completed run. User chose successful correct-token flips as the ranking criterion:
  number of successful MATCHA target layers, descending; ties use maximum margin gain
  among successful layers, then item ID. Six tests pass. Outputs and all selected trials
  are under Numerical/top10_prompt_flips/. 71/133 primary prompts have at least one
  MATCHA flip; the top example flips at 20/25 layers. MATCHA plots never attribute a
  mixture to a single Gemma layer; separate ridge panels show explicit source-target
  cells for the same selected prompts. See PLOTS.md. This does not change registration.
  User subsequently requested all improved prompts: --all-improved includes all 71
  MATCHA-flipped prompts, with a full overview and eight paginated sets under
  Numerical/all_prompt_flips/. Open index.html to browse. Nine tests cover ranking,
  pagination and gallery generation; the original top-ten outputs stay unchanged.
- GitHub publication preparation adds README.md, PUBLISHING.md and publication.gitignore.
  The root .gitignore remains frozen; supplementary rules are applied through the local
  .git/info/exclude. Full Mode A JSON trial records and small map metadata are included
  in Git; large states, map/model weights, backup archives and runtime locks are excluded.
  Preserve the scientific commit history when publishing to the requested MATCHA branch.

## 3. Models (both verified in the earlier studies)

| | Gemma 3 1B IT | Ministral 3 3B Instruct 2512 (BF16) |
|---|---|---|
| Checkpoint @ revision | `google/gemma-3-1b-it` @ `dcc83ea841ab6100d6b47a070329e1ba4cf78752` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `b6d637bef2393152b3da2b2fde72eecdee30557e` |
| Layers / hidden | 26 / 1,152 | 26 / 3,072 |
| Class | `Gemma3ForCausalLM` | `Ministral3ForCausalLM`, keys `language_model.*` remapped (vision tower skipped) |
| Tokenizer | default | `fix_mistral_regex=True` (shipped tokenizer splits `[/INST]`; wrong on all 12,000 prompts) |
| Instruction | system message, folded into the first user turn by the template | system message → `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]` (without it the template inserts a long default prompt) |
| Stop IDs | {1, 106} | {2} |
| Template sha256 | `7de1c58e…dd3c4` | `0701cfbd…46f9b` |
| Download | all safetensors | `model-*.safetensors` only (repo also has a 7.7 GB `consolidated.safetensors`) |

Both: BF16, eager attention, `use_kernels=False`, deterministic CUDA, TF32 off, seed 42, tied
embeddings, no softcapping. Together about 9 GB of GPU memory.

## 4. Inputs (frozen; read-only)

`Inputs/ministral/` (from Mistral_Study, RTX 4000 Ada pod):
`answers.csv`, `answer_question_metrics.json`, `greedy_responses.jsonl` (token IDs of every answer),
`pair_selection.json` (2,627 pairs / 425 questions; rules A1-A3, B1-B3, C1-C3), `split.json`
(tuning 213 / test 212 questions), `chosen_layers.json`, `mechanistic_adjacent_question_means.csv`,
`patching_analysis.json`, `experiment_settings.json`.

`Inputs/gemma_team/` (team's Gemma run on another GPU, L4): `answers.csv`,
`answer_question_metrics.json`, `pair_selection.json`, `mechanistic_adjacent_question_means.csv`,
`experiment_settings.json`.

`data/`: TriviaQA questions, paraphrases, `quality_flags.json`, `team_review_exclusions.json`.

Results to know:
- Ministral greedy 4,093/12,000; patching repair peak **23→24** (secondary 17→18), lens peak 24→25;
  repair hit rate 17.4% vs unrelated 6.4% (layers 1-25, question-balanced).
- Gemma (team): repair peak **15→16**, lens peak 24→25; repair 41.9% vs unrelated 5.4%.
- Same-prompt agreement (team Gemma labels × Ministral labels, 12,000 prompts): both right 1,656;
  Gemma right & Ministral wrong **493** (229 q); Ministral right & Gemma wrong 2,437 (802 q);
  both wrong 7,414.
- After quality filters, Gemma-right/Ministral-wrong items: **242 prompts / 118 q** (secondary set);
  with "Ministral right on ≥1 other wording" **137 prompts / 80 q** (primary set). These counts use the
  team's Gemma labels and will change slightly once Gemma is re-run on this pod (step 1).

## 5. Agreed design (pre-register before any activations are collected)

All GPU steps on one RTX 4000 Ada pod (same GPU type as the Ministral baseline).
User-confirmed plan: learn the Gemma → Ministral maps on **LIMA prompts**, then freeze
the maps and evaluate cross-model activation patching on **TriviaQA**. TriviaQA activations
and repair outcomes are not used to fit normalization, train maps, or select map hyperparameters.

1. **Gemma greedy on this pod**, all 12,000 prompts, so "Gemma right" holds on this GPU.
2. **`build_eval_set.py`** (stdlib) → `Numerical/eval_items.json` and `Numerical/design.json`; commit.
   - Items: same prompt (question, wording); Ministral wrong, Gemma right (this pod); rules A/B/C on
     both models' answers; Ministral's correct and wrong answers diverge at the **first** token
     (no shared prefix, which cannot be aligned across tokenizers).
     Primary: Ministral right on ≥1 other wording (c = Ministral's own correct first token).
     Secondary: drop that condition (c = first token of Gemma's correct answer in Ministral's tokenizer).
   - w = Ministral's wrong first token on the prompt. Hit = c becomes Ministral's argmax.
   - Control donors: Gemma-wrong (a wording of the same question where Gemma is wrong, else a
     both-wrong prompt), shuffled (Gemma-right prompt of another evaluation question, seed 42).
   - Map no-op set: ~500 both-right TriviaQA prompts.
   - Map training data: paired Gemma/Ministral last-prompt-token activations on LIMA prompts;
     no LIMA responses or correctness labels are used. Freeze the dataset revision, prompt
     extraction/rendering, and disjoint train/validation/test prompt IDs before collection.
     Agreed: 90/10 split of the official 1,030 training records (927 train / 103 validation),
     seed 42; the official 300 test prompts stay held out. These are this study's split choices,
     not a reported exact MATCHA split. Use the first user turn, conversations[0], only.
     User-approved duplicate handling: exclude train:547 (first-user prompt duplicates test:83),
     retain test:83, do not reshuffle or backfill. Final counts: 926 / 103 / 300. Record the
     excluded ID and reason in the manifest; preserve raw files and the initial prepared output.
     Agreed after the tokenizer audit: LIMA cap 2,048 tokens, TriviaQA cap unchanged at 1,024;
     never truncate. All 1,330 audited LIMA prompts fit. Use the existing system instruction
     and model-specific templates. Split handling after any duplicate/overlap exclusions must
     be resolved before registration. Scripts/audit_lima.py collects no activations.
     Audit overlap with TriviaQA evaluation questions; **no evaluation question may appear
     in map training.** Use LIMA validation only for map hyperparameters and early stopping.
3. **`collect_states.py`**: one prompt-only forward pass per model per prompt (no generation):
   prefill `prompt[:-1]`, one captured step on the last prompt token, save all 26 block outputs.
   Store separate LIMA and TriviaQA arrays (float16), with a frozen key order for each dataset:
   Gemma [N, 26, 1152] and Ministral [N, 26, 3072]. LIMA supplies map training/validation/test
   states; TriviaQA supplies evaluation items, control donors, and no-op states. Collecting
   all 12,000 TriviaQA prompts' states is no longer required for map training.
   On TriviaQA, check that the top token equals each model's own greedy first token.
4. **`train_maps.py`**, Gemma → Ministral, per-layer normalization (mean/std pooled per layer, fitted
   on LIMA training prompts only; map back with target statistics). All map baselines use the
   same LIMA splits; freeze checkpoints and normalization before TriviaQA patching:
   - **MATCHA** (Sudakov et al., arXiv 2610.09058; no public code, implement it): learned query per
     target layer, input-dependent keys `X^s W^K`, α = softmax(QKᵀ/(√d·T)) ∈ R^{26×26}, mix
     `α X^s`, shared projection W (1152→3072), residual FF (Linear-GELU-Linear), MSE loss, AdamW,
     cosine schedule, early stopping. Small sweep: T ∈ {1, 4}, lr ∈ {1e-3, 3e-4}, FF width 512.
   - **Per-layer-pair ridge** (closed form, every Gemma × Ministral layer pair): the alignment grid
     and the single-source-layer instrument.
   - **Same-layer map** (MATCHA with α = identity; both models have 26 layers).
   - Outputs: `Maps/*.pt`, `Maps/map_eval.json` (held-out R², cosine, retrieval R@1 per layer),
     α matrix and ridge R² grid figures.
5. **`stitch.py`** (reuse `patch.py` machinery): for each item, each Ministral layer L′ = 1..25 and
   each condition, prefill Ministral, then on the last-token step replace block L′'s output with the
   denormalized mapped vector. Conditions: `gemma_right` (same prompt), `gemma_wrong`, `shuffled`,
   `random` (norm-matched), `self` (Ministral's own state, must leave logits exactly unchanged),
   `map_noop` (both-right prompts; does c survive). Maps: MATCHA and same-layer over all 25 layers;
   ridge on the grid Gemma {8,12,15,16,18,22} × Ministral {12,16,18,20,23,24}.
   User-confirmed: **Mode A only for the main experiment: full replacement.** Mode B difference
   transfer `h + map(Gemma right) − map(Gemma wrong)` is deferred to a later optional follow-up
   on items whose question is mixed for Gemma; do not include it in the current trial matrix.
   User-approved random control: match the mapped Gemma-correct vector's L2 norm for the same
   item/map/target layer; use a deterministic isotropic random direction shared across maps.
   Per trial: float32 margin logit(c) − logit(w), top token, hit, and whose answer won (c / w / other).
   Checks: self exact; baseline top token = w; cache unchanged. Resumable, manifest-bound.
6. **Analysis** (stdlib + matplotlib): question-balanced hit rate per layer and condition, overlaid
   on Ministral's within-model repair curve (ceiling); primary contrasts gemma_right − gemma_wrong
   and gemma_right − shuffled with a question bootstrap (2,000 draws, seed 42). User-approved
   correction: the average over layers 1–25 is confirmatory; the observed best layer is descriptive
   only (the secondary set overlaps the primary set, so it is not independent layer selection).
   Report whose-answer-wins by layer; map-noop
   survival; is the ridge cell Gemma 15/16 → Ministral 23/24 the best?
7. Optional: secondary set, reverse direction Ministral → Gemma (2,437 prompts).

**Interpretation note.** MATCHA is trained to predict Ministral's own states, so a perfect map would
reproduce Ministral's wrong state. The mapped state is roughly E[Ministral state | Gemma state];
the experiment asks whose answer survives stitching. Offline fit (R²) is not evidence of usability
(Pythia negative result, arXiv 2606.03280: good R², replacement destructive, norms ~100× off).
Hence the controls, multiple maps, normalization and mode B.

The earlier ~2 GPU-hour estimate assumed TriviaQA map training. Re-estimate collection and
training time after freezing the LIMA prompt selection and lengths.

## 6. Invariants (do not break)

1. **Pre-registration:** eval items, design, maps, conditions and metrics are committed before
   states are collected; selections use only data allowed by the design; results never feed back
   into item selection.
2. **Same GPU** for every compared run; Ministral targets must reproduce their greedy first token.
3. **Layer numbering 1-based:** layer L = output of block L before the final norm; layer 26 is the
   endpoint, excluded from peaks; readout = `lm_head(final_norm(h))`, float32 log-softmax.
4. **Generation path:** prefill `prompt[:-1]`, then single cached steps (`step()`), hooks capture
   block outputs; `self_check` exact readout identity for each model.
5. **Scoring:** strict normalized exact match, `scoring.py` unchanged.
6. **Runs:** per-item atomic records, `run_manifest.json` bound to model, revision, device, versions,
   input and code hashes; resume refuses mismatches; pilots use their own `--out`; never rerun a
   finished run with `--limit`.
7. **Statistics:** question-level bootstrap, 2,000 draws, seed 42, same resamples for every condition.
8. Do not modify `Inputs/`, `data/`, or finished runs. Keep `licenses/` with every copy.

## 7. Environment

- **GPU work runs on RunPod; Subhraneel runs it and pastes output back.** Keep everything under
  `/workspace` (`/workspace/venv`, `HF_HOME=/workspace/hf`). Every new shell:
  `source /workspace/venv/bin/activate && export HF_HOME=/workspace/hf`.
- Run long jobs in `tmux`. Use `set -o pipefail`, **not** `set -e`, at an interactive prompt
  (`set -e` closes the SSH session on the first error).
- Fresh pod: `pip uninstall -y torchvision torchaudio flash-attn xformers kernels`, then
  `pip install -r requirements.txt`, `hf auth login` (Gemma license accepted).
- Laptop is Windows, **PowerShell**. Give pod commands in bash and laptop commands in PowerShell.
  `scp` one file per command (no `{a,b}` brace lists; Windows scp uses SFTP), key at
  `$HOME\.ssh\id_ed25519`, capital `-P` for the port. Check sha256 on both ends
  (`sha256sum` / `certutil -hashfile <f> SHA256`).
- Pod: RTX 4000 Ada, $0.36/hr. Stop, don't terminate, between sessions; back up results first.

## 8. Known pitfalls

- Ministral: wrong class load randomly initializes all weights (key prefix); shipped tokenizer is
  broken; default system prompt if none is passed; `layer_types` unset in its config.
- Gemma template folds the system message into the user turn; positions differ across models, so
  only the **last prompt token** is aligned. Never align generated-token positions across models.
- MATCHA's own results: Gemma pairs were its weakest; restricting to a single source layer hurts;
  input-dependent α matters. Use ridge as the single-layer instrument.
- Mapped vectors must be denormalized with the target layer's statistics before stitching.

## 9. Working with Subhraneel

- Be concise and direct; honest assessments, including null results; fix mistakes plainly.
- Exact, copy-pasteable commands; say where outputs go.
- Ask before protocol decisions (item rules, conditions, layer choices, what is compared). Small
  implementation choices don't need asking.

## 10. References

- MATCHA: Sudakov, Bar-Shalom, Frasca, Maron, *Learning Cross-Model Activation Alignments with
  Explicit Many-to-Many Layer Maps*, arXiv 2610.09058.
- *A Negative Result on Cross-Model Activation Transfer in a Pythia Multi-Hop Setting*, arXiv
  2606.03280 (code: github.com/jaysinailabs/cross-model-activation-transfer).
- Oozeer et al., *Activation Space Interventions Can Be Transferred Between Large Language Models*,
  ICML 2025, arXiv 2503.04429.
- Zhang & Nanda, *Towards Best Practices of Activation Patching*, ICLR 2024.
