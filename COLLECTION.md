# LIMA activation collection

The collector implements the unchanged registration at `ccdcd67`. It collects both models'
states on the 1,329 prepared LIMA prompts using the frozen `load_models.py` functions.
No answer is generated: prefill all but the last prompt token, then capture the last token's
pre-final-norm output at every one of the 26 decoder blocks. A second uncaptured cached step
checks that hooks did not change logits. Final-layer readout is checked exactly per prompt.

## Install the committed snapshot on the pod

The delivery archive contains a self-contained Git bundle with the registered inputs and
the collector implementation. Extract the archive under `/workspace`, then clone to a fresh
directory. This preserves the previous project folder and finished runs.

```bash
cd /workspace
tar -xzf crossmodel_collection.tar.gz
git clone --branch codex/crossmodel-preregistration \
  /workspace/crossmodel_collection.bundle \
  /workspace/CrossModel_Study_registered
```

If that destination already exists, do not overwrite it. Inspect its status or use another
fresh directory. Scripts locate their project root relative to their own path.

Use the already prepared environment and shared model cache:

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered
set -o pipefail
python -I Scripts/check_preregistration.py
```

## Pilot before full collection

Run inside `tmux`. The first pilot on a fresh pod downloads the pinned model weights;
Ministral's redundant consolidated checkpoint is excluded by the frozen loader.

```bash
python -I Scripts/collect_states.py \
  --limit 4 --out States/lima_pilot_4 \
  2>&1 | tee /workspace/lima_pilot_4.log
```

The deterministic pilot includes the longest retained prompt (1,714 tokens across either
tokenizer), plus training, validation, and test examples. Both models must pass the exact
self-checks and per-item checks and end with `OK: LIMA pilot complete.` Stop and investigate
any failure; do not change item selection or discard the longest prompt.

After the pilot passes:

```bash
python -I Scripts/collect_states.py \
  2>&1 | tee /workspace/lima_collect_all.log
```

The full output is `States/lima/`. A pilot cannot use that full-run destination. If interrupted,
rerun the identical command: checksummed per-prompt records resume without repeating finished
captures. A changed manifest refuses resume. One model is loaded at a time to reduce memory use.
Package versions must equal the registered Gemma greedy environment.

## Outputs and verification

- `gemma.npy`: float16 `[1329, 26, 1152]`.
- `ministral.npy`: float16 `[1329, 26, 3072]`.
- `keys.json`: shared array order, original LIMA IDs, split labels, hashes, and audited lengths.
- `records/<model>/`: one state array and atomic JSON commit marker per prompt.
- `run_manifest.json`: registration and implementation commits, input/code hashes, models,
  selected keys, versions, GPU/runtime information, and numerical settings.
- `<model>_checks.json`, `<model>_summary.json`, `summary.json`: exact-check results, storage
  diagnostics, checksums, and completion status.

The two aggregate arrays occupy about 292 MB (decimal); keeping resumable records alongside
them uses about twice that plus metadata. Float16 non-finite values stop collection. Native
BF16-versus-stored-FP16 conversion error is recorded. Raw-versus-native-greedy argmax differences
on LIMA are diagnostic (there are no LIMA greedy answer labels); required TriviaQA states will
later be checked against their frozen greedy first tokens under the registered rules.

Verify the completed full output, without loading models or using a GPU:

```bash
python -I Scripts/collect_states.py --verify-only
```

For the pilot, include its identical `--limit 4 --out States/lima_pilot_4` arguments with
`--verify-only`. Verification checks individual arrays/metadata, aggregate checksums and
row equality, key order, summaries, and committed provenance. It does not rewrite completed
outputs. Back up `States/lima/` and the source snapshot before stopping a nonpersistent pod.

The collector has CPU integration tests using a tiny 26-block model and the actual frozen
prefill/step/hook functions, without downloading checkpoints:

```bash
python -I Tests/test_collect_states.py
```

CPU tests do not establish correctness on the actual checkpoints or CUDA; that is the pilot's
purpose. After verified full collection, implement and run MATCHA training on the registered
training/validation splits; do not use the 300 test states for checkpoint selection.
