# Registered TriviaQA activation collection

The next stage uses the fixed keys in `Numerical/eval_items.json`; it does not rerun item
selection or fit any maps. `Numerical/frozen_maps.json` records the exact validation-selected
checkpoints and inference-artifact hashes before any TriviaQA activation is collected.
The chosen MATCHA is T=1, lr=0.001, epoch 27. The same-layer map is lr=0.001, epoch 31.
The registered ridge source factors and shared training data are frozen alongside them.

`Scripts/collect_triviaqa.py` leaves the completed LIMA collector/trainer and their bound
source files unchanged. The frozen registration and map hashes must verify, and the new
collector plus map-freeze descriptor must be committed before it can start GPU work.

## Deploy

Upload `crossmodel_triviaqa.tar.gz` from the laptop. On the pod, compare its SHA256 to the
laptop's, then fast-forward the existing registered checkout:

```bash
cd /workspace
tar -xzf crossmodel_triviaqa.tar.gz
cd /workspace/CrossModel_Study_registered
git fetch /workspace/crossmodel_triviaqa.bundle codex/crossmodel-preregistration
git merge --ff-only FETCH_HEAD
```

The update adds source code and freeze metadata. Existing `Maps/lima/` and `States/lima/`
stay in place. If local tracked files differ, inspect the changes instead of resetting them.

## Pilot and full collection

Use `tmux`, the pinned environment, and the RTX 4000 Ada:

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered
set -o pipefail

python -I Scripts/collect_triviaqa.py --limit 6 --out States/triviaqa_pilot_6 \
  2>&1 | tee /workspace/triviaqa_pilot_6.log
```

The pilot includes each model's longest required prompt plus fixed primary, donor, no-op,
and secondary examples as applicable. Source models load one at a time. A fresh pod will
download pinned model weights again; the numerical data/maps are already restored and
are not recomputed. This stage does not generate answers or measure patching outcomes.

Only after `OK: TriviaQA pilot complete.`:

```bash
python -I Scripts/collect_triviaqa.py \
  2>&1 | tee /workspace/triviaqa_collect_all.log
```

For each prompt, the script checks:

- Rendered token IDs exactly equal that model's frozen greedy prompt IDs; TriviaQA cap stays 1,024.
- Captured and uncaptured cached-step logits are bit-identical.
- Final-layer state readout reproduces those logits exactly.
- Raw-logit argmax and native-BF16 greedy argmax both equal the saved greedy first token.
- Captured BF16 states and stored FP16 states are finite; storage conversion error is recorded.

A failed reproduction stops collection. The script does not drop a prompt, change donor
assignments, redefine a correct/wrong token, or substitute another evaluation item.

## Outputs

Full collection writes `States/triviaqa/`:

| Array | Shape | Contents |
|---|---|---|
| `gemma.npy` | `[902,26,1152]` | Evaluation prompts, Gemma wrong/shuffled donors, both-right no-op prompts |
| `ministral.npy` | `[736,26,3072]` | Evaluation targets and both-right no-op prompts |

The key sets differ between models. **Do not align these arrays by row number.**
`keys.json` provides each model's separate mapping from frozen prompt key to array index,
with expected first token, question/variant IDs, prompt hash, and prompt length. Every
row captures the last prompt token after all 26 blocks, before final normalization.

`run_manifest.json` binds the original registration, collection implementation, frozen maps,
source answers, selected keys, device, runtime versions, and code. Each state file has an
atomic JSON commit marker with checksums of both its numeric payload and metadata. Model
summaries and the final `summary.json` are written after complete verified aggregation.

Rerun the identical command after interruption. Manifest differences refuse resume, corrupt
records stop the run, and completed model arrays are checked rather than regenerated.
The two aggregate arrays occupy about 171 MB; per-prompt resume records roughly double that.

Verify complete output without loading model weights or using the GPU:

```bash
python -I Scripts/collect_triviaqa.py --verify-only
```

For a pilot, include the same `--limit 6 --out States/triviaqa_pilot_6` arguments. Back up
the output and license notices before stopping a nonpersistent pod:

```bash
tar -czf /workspace/triviaqa_states.tar.gz States/triviaqa licenses
sha256sum /workspace/triviaqa_states.tar.gz
```

The synthetic CPU tests exercise the actual frozen loader's hook/cached-step functions on
a tiny 26-block model, without downloading checkpoints or fitting to real TriviaQA states:

```bash
python -I Tests/test_collect_triviaqa.py
```

The next implementation is Mode A stitching. It will use the frozen maps and explicit
prompt-key lookups, freshly captured native target states for exact self replacement,
and the registered controls/layer grid. No stitching results exist yet.
