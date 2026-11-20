# Mode A stitching

`Scripts/stitch.py` implements the frozen replacement experiment. The registration, donor
keys, target tokens, map choices, conditions, and layer grid remain unchanged. No map fitting
or item selection occurs in this script. Mode B is not implemented in this run.

## Deploy and pilot

Upload the delivery archive, compare SHA256 on both computers, then update the registered
checkout without touching the completed states or maps:

```bash
cd /workspace
tar -xzf crossmodel_stitching.tar.gz
cd /workspace/CrossModel_Study_registered
git fetch /workspace/crossmodel_stitching.bundle codex/crossmodel-preregistration
git merge --ff-only FETCH_HEAD
```

Inside `tmux`:

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered
set -o pipefail

python -I Scripts/stitch.py --limit 2 --out Runs/stitching/pilot2 \
  2>&1 | tee /workspace/stitch_pilot2.log
```

The pilot includes two repair targets and two both-right targets, with different questions
where possible and the longest target prompt. It uses all registered maps, conditions, and
layers. Check mechanics and runtime; do not use its outcomes to change the registered design.
Only after `OK: Mode A pilot complete.`:

```bash
python -I Scripts/stitch.py 2>&1 | tee /workspace/stitch_mode_a.log
```

## What runs

The default main run has 133 repair prompts (77 questions) and 500 separate both-right
no-op prompts. It writes 5,064 atomic map-target records containing 100,190 trial rows.
This is substantially more work than hidden-state collection. Use the pilot's timing for
planning, and keep the full run in `tmux`.

- MATCHA and same-layer: target layers 1–25.
- Ridge: Gemma source {8,12,15,16,18,22} × Ministral target {12,16,18,20,23,24}.
- Repair conditions: correct Gemma donor, wrong Gemma donor, shuffled donor, norm-matched
  random vector, and exact native self replacement.
- Both-right condition: map the same-prompt Gemma state and measure survival of Ministral's
  own correct first token. These targets are separate from the repair-rate denominator.

The optional secondary population remains off by default. To include its registered
234 prompts, use a separate output:

```bash
python -I Scripts/stitch.py --include-secondary --out Runs/stitching/with_secondary
```

Shared prompt interventions are run once and scored against both registered correct-token
definitions. Population-specific metrics are kept separate. The optional run never supplies
a layer choice or other tuning decision for the confirmatory primary experiment.

## Inference and checks

First, the runner verifies the full TriviaQA collection and frozen checkpoint hashes.
It maps the same ordered 902 Gemma state stacks into float32 target vectors, storing only
the registered target layers. Learned maps use batches of 32; ridge uses one full source
batch per registered source layer. All pilot/main/secondary runs use this same source order
and mapping geometry. Mapped arrays are checksummed, resumable derived data under the new
run directory, not modifications to the fitted maps.

For each Ministral target, reproduce the saved prompt IDs and greedy first token, prefill
`prompt[:-1]`, and capture its native final-prompt-token state at all 26 blocks. Every trial
runs the final prompt token on its own deep copy of that prefix cache. One hook replaces
one block output with the denormalized mapped vector, cast to native BF16; earlier token
positions are never replaced, and patches never accumulate.

Self replacement uses the freshly captured native BF16 state, not the FP16 backup. Its
full-vocabulary logits must equal the untouched baseline exactly, at every used layer.
Self checks are reused across maps for the same target/layer because they are identical.
They are also checked internally for no-op targets. The prefix cache's KV tensors and
sequence length must remain unchanged, and a fresh unpatched step must still reproduce
baseline logits after every completed map-target record. Hooks are removed in `finally`.

The random control uses the registered SHA256-derived CPU generator seed for item/layer,
with one direction shared across maps. Its float32 magnitude matches the mapped correct
donor before the native BF16 cast. CPU random-vector work uses one thread for reproducibility.
The pre-cast and injected norms are recorded. A saved-versus-current target state difference
is diagnostic and includes the expected FP16 storage conversion; exact self uses native states.

Records contain raw-logit argmax, float32 logit(c)−logit(w), hit, and c/w/other classification
for each applicable population. No-op margins are null because no wrong-token contrast is
defined there. A wrong baseline, non-finite intervention/logits, failed identity, or cache
mutation stops the run; it does not drop an item or redefine its target tokens.

## Outputs, resume, and backup

Default output: `Runs/stitching/mode_a/`.

- `run_manifest.json`: original registration, implementation commit, exact task matrix,
  frozen maps, state/code hashes, versions, GPU, CPU-thread setting, and mapping batch geometry.
- `mapped/<map>.npy` and `.json`: checksummed raw-space mapped donor vectors, shared source order.
- `records/<map>/<repair_or_noop>__<prompt_key>.json`: one atomic, checksummed map-target record.
- `summary.json`: completion and trial counts. Question-balanced inference is a separate step.

Rerun the identical command after interruption. Completed records and mapped arrays are
verified instead of rerun; a changed manifest refuses resume. If an item is only partly
complete, its new baseline must match the logit hash in its earlier records. A finished
run is never silently overwritten.

Verify complete main output on CPU:

```bash
python -I Scripts/stitch.py --verify-only
```

For a pilot/optional run, include its identical selection/output arguments with `--verify-only`.
After successful verification, archive the full run and license notices before stopping
a nonpersistent pod:

```bash
tar -czf /workspace/stitch_mode_a.tar.gz Runs/stitching/mode_a licenses
sha256sum /workspace/stitch_mode_a.tar.gz
```

CPU tests use synthetic states and the actual frozen cached-step functions on a tiny model:

```bash
python -I Tests/test_stitch.py
```

They cover exact self/endpoint behavior, independent cache checks, norm-matched random
directions, donor/target lookups, primary/secondary scoring, no-op survival, record corruption,
and mapped-vector serialization. They do not replace the actual-model CUDA pilot.

Next is the question-balanced repair analysis and registered paired question bootstrap.
The confirmatory statistic averages layers 1–25 on primary MATCHA items; best-layer
findings remain descriptive. Good offline map fit does not establish repair.
