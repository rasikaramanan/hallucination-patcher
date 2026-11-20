# LIMA map training

`Scripts/train_maps.py` implements the unchanged design registered at `ccdcd67`. It loads
saved activations, not the base LLMs. All production map fitting and numerical evaluation
run on the RTX 4000 Ada with the registered package versions, deterministic algorithms,
FP32 neural maps, FP64 ridge solves, and TF32 disabled.

## Deploy without copying the collected states again

The delivery archive contains a self-contained Git bundle. Extract it under `/workspace`,
then fast-forward the existing registered checkout. This only updates the tracked code and
instructions; `States/lima/` stays in place and finished runs are not overwritten.

```bash
cd /workspace
tar -xzf crossmodel_training.tar.gz
cd /workspace/CrossModel_Study_registered
git fetch /workspace/crossmodel_training.bundle codex/crossmodel-preregistration
git merge --ff-only FETCH_HEAD
```

If Git reports local tracked-file changes, stop and inspect those changes instead of resetting
the checkout. The original registration and its bound sources must remain unchanged.

## Pilot and full run

Run inside `tmux` using the existing environment:

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/CrossModel_Study_registered
set -o pipefail

python -I Scripts/train_maps.py --pilot --out Maps/lima_pilot \
  2>&1 | tee /workspace/map_pilot.log
```

The mechanics pilot uses the first 128 registered training prompts and 32 validation
prompts, two epochs, one configuration each of MATCHA and same-layer, and ridge source
layers 1 and 2 (all 26 targets, full penalty grid). Its plots/metrics use validation only.
It never evaluates the official 300 test prompts, and its outputs are not study results.
The full-size layer/hidden dimensions and FF width are preserved to exercise the GPU path.

Only after `OK: map pilot complete.`, start the registered full sweep:

```bash
python -I Scripts/train_maps.py 2>&1 | tee /workspace/train_maps.log
```

The runner first verifies committed provenance and every collected record/aggregate. It
fits scalar per-layer population mean/std on the 926 training prompts only, accumulating
in float64, then normalizes neural-map inputs/targets in float32. Validation and test
states never contribute to those statistics. Normalization is saved with every inference map.

The full run fits:

- Four MATCHA configurations: temperatures 1 and 4 × learning rates 0.001 and 0.0003.
- Two same-layer configurations: learning rates 0.001 and 0.0003, with identity layer mixing.
- Ridge on all 26×26 layer pairs, selecting a penalty per cell from the registered seven-value grid.

Neural training uses batch size 32, AdamW with no weight decay, 10% linear warmup followed
by cosine decay over the planned 60-epoch update count, and early stopping after five
non-improving epochs. Seed 42 is reset for every configuration. The feature-map parameters
start identically across configurations; MATCHA's learned queries use N(0,1), and linear
layers use PyTorch's default initialization. Exact validation ties retain the earlier
epoch/configuration/penalty in the registered order. There is no train+validation refit.

Only after all maps have been selected on validation does the default `all` stage evaluate
the 300 official LIMA test prompts. It computes raw-space per-layer R², cosine, and cosine
nearest-neighbor R@1; ties follow the registered test-array order. Undefined metrics have
explicit null/reason fields, with no prompt dropping. The alpha plot averages validation
prompts only; the ridge grid shows held-out R² using validation-selected penalties.

## Resume and inspect

Rerun the identical command after interruption. Every neural epoch saves two alternating
checkpoint slots and an atomic, checksummed cursor, preserving model/Adam state, best
weights, patience, global update count, and CPU/CUDA/shuffle RNG states. Interruption before
the cursor advances leaves the previous epoch usable. Completed configurations are not
retrained. Ridge resumes at a completed source layer. Manifest changes refuse resume.

Production stages can also be run separately, without changing the selected configurations:

```bash
python -I Scripts/train_maps.py --stage train
python -I Scripts/train_maps.py --stage evaluate
```

The second command requires all registered maps and validation selections to be complete
and checksum-verified. `--stage` is an execution control, not an alternate protocol.

The default output is `Maps/lima/`:

- `run_manifest.json`: state/code hashes, original registration, implementation commit,
  exact configurations, split indices, runtime, and pilot/full status.
- `normalization.pt`, `normalization.json`: train-only statistics and checksum.
- `learned/<configuration>/best.pt`: inference checkpoint, including architecture and statistics.
- `learned/<configuration>/resume_*.pt`, `resume.json`, `complete.json`: resumable training and history.
- `ridge/shared.pt` and `source_01.pt` through `source_26.pt`: the factorized ridge bank.
- `selected.json`: the validation-only checkpoint choices.
- `map_eval.json`: held-out metrics; `matcha_alpha.png`, `ridge_r2.png`: diagnostic figures.
- `summary.json`: completion marker and hashes of every output artifact.

Ridge checkpoints store shared normalized training states plus source Gram eigensystems
and the selected penalties. This is the closed-form dual solution with an unpenalized
intercept; no explicit matrix inverse or dense 676-map checkpoint bank is needed.
Allow roughly 3 GB for the full map outputs, including resumable neural checkpoints.

Verify a completed full run on CPU without fitting or using the GPU:

```bash
python -I Scripts/train_maps.py --verify-only
```

For a pilot, include its identical `--pilot --out Maps/lima_pilot` arguments. Back up the
entire `Maps/lima/` directory with its registered source snapshot before stopping the pod.

`map_models.load_aligned_map()` loads a learned checkpoint and accepts raw batched Gemma
states `[B,26,1152]`, returning denormalized float32 Ministral states `[B,26,3072]`.
`map_models.RidgeBank.predict(..., source_layer=L)` has the same raw-space interface for
one 1-based source layer. Subsequent stitching must cast to the native target residual dtype.

Synthetic tests do not fit maps to the real LIMA states on the laptop:

```bash
python -I Tests/test_train_maps.py
```

These cover train-only statistics, MATCHA's formula and gradients, identity ablation,
bitwise-equivalent interrupted/resumed optimization, checkpoint corruption/orphan recovery,
early stopping, ridge agreement with the primal closed-form solution, held-out metrics,
checkpoint inference, and the complete synthetic fit/select/evaluate/plot pipeline.
Actual CUDA correctness and performance must still be established by the pod pilot.

After successful training, freeze the selected maps. The next experiment stage is collecting
the registered TriviaQA states and running Mode A stitching; offline map fit alone does
not establish answer repair.
