"""Collect all 26 last-prompt-token block outputs for both models on registered LIMA prompts.

Pilot (includes longest prompt):
  python -I Scripts/collect_states.py --limit 4 --out States/lima_pilot_4
Full collection:
  python -I Scripts/collect_states.py
Resume with the identical command. Add --verify-only for a CPU-only integrity check.
No answer tokens are generated; all states are before the final normalization layer.
"""
import argparse
from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("gemma", "ministral")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(json_bytes(value))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_once(path, value):
    if path.exists():
        require(path.read_bytes() == json_bytes(value), f"Existing file differs: {path}")
    else:
        atomic_json(path, value)


@contextmanager
def exclusive_output(out):
    """OS-released lock survives crashed writers without requiring manual stale-lock deletion."""
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.parent / ("." + out.name + ".lock")
    handle = lock_path.open("a+b")
    locked = False
    try:
        if handle.seek(0, 2) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as error:
            raise RuntimeError(f"Another collector is using {out}; do not run two writers") from error
        yield
    finally:
        if locked:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def select_rows(rows, limit):
    if limit is None:
        return rows
    require(0 < limit < len(rows), "Pilot limit must be between 1 and 1328")
    longest = max(range(len(rows)), key=lambda i: max(rows[i]["lengths"].values()))
    priority = [longest]
    for split in ("train", "validation", "test"):
        index = next(i for i, row in enumerate(rows) if row["split"] == split)
        if index not in priority:
            priority.append(index)
    priority.extend(i for i in range(len(rows)) if i not in priority)
    return [rows[i] for i in sorted(priority[:limit])]


def record_stem(item_id):
    split, index = item_id.split(":")
    require(split in ("train", "test") and index.isdigit(), f"Invalid registered item ID: {item_id}")
    return split + "__" + index


def bind_manifest(out, manifest):
    path = out / "run_manifest.json"
    if path.exists():
        old = read_json(path)
        changed = sorted(k for k in set(old) | set(manifest) if old.get(k) != manifest.get(k))
        require(not changed, f"Resume refused; manifest differs in {changed}. Use a fresh --out.")
    else:
        require(not any(out.iterdir()), f"Output contains files without a manifest: {out}")
        atomic_json(path, manifest)
    return sha(path)


def verify_registration(root):
    result = subprocess.run([sys.executable, "-I", str(root / "Scripts/check_preregistration.py")],
                            cwd=root, capture_output=True, text=True)
    require(result.returncode == 0, "Pre-registration check failed:\n" + result.stdout + result.stderr)
    print(result.stdout.splitlines()[-1], flush=True)
    return subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "Numerical/design.json"],
                                   cwd=root, text=True).strip()


def implementation_commit(root):
    path = "Scripts/collect_states.py"
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", path], cwd=root, text=True).strip()
    require(len(commit) == 40, "Commit the collection implementation before starting a GPU run")
    committed = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=root)
    require(committed == (root / path).read_bytes(), "Collector differs from its implementation commit")
    return commit


def make_manifest(root, rows, limit, registration_commit, collector_commit, runtime):
    design = read_json(root / "Numerical/design.json")
    inputs = ("Numerical/design.json", "Numerical/eval_items.json", "Numerical/lima_prepared_v2/manifest.json",
              "Numerical/lima_prepared_v2/prompts.jsonl", "Numerical/lima_length_audit/audit.json")
    return {"schema_version": 1, "dataset": "lima", "registration_commit": registration_commit,
            "implementation_commit": collector_commit, "models": design["models"], "runtime": runtime,
            "pilot": limit is not None, "limit": limit, "n_selected": len(rows), "n_registered": 1329,
            "pilot_selection": "Longest across either tokenizer, then first of each split, then original order; output in original order",
            "keys": [row["id"] for row in rows], "splits": [row["split"] for row in rows],
            "collection": design["collection"], "execution": design["execution"],
            "checks": "Per model self_check; per item capture/uncaptured exact-logit equality, final-layer exact readout, finite BF16/FP16 states, audited prompt length",
            "input_sha256": {name: sha(root / name) for name in inputs},
            "code_sha256": {name: sha(root / "Scripts" / name)
                            for name in ("collect_states.py", "load_models.py", "check_preregistration.py")}}


def capture_one(lm, row, api):
    """One prefill + one captured step; a second uncaptured step verifies the greedy path."""
    import torch

    ids = api.prompt_ids(lm, row["prompt"], dataset="lima")
    require(len(ids) == row["lengths"][lm.name], f"{row['id']}: prompt length differs from registered audit")
    began = time.monotonic()
    with torch.inference_mode():
        states, logits, prefix_cache = api.last_token_states(lm, ids)
        require(tuple(states.shape) == (lm.n_layers, lm.hidden_size), "Wrong captured-state dimensions")
        require(states.dtype == logits.dtype == torch.bfloat16, "Native states/logits must be BF16")
        require(bool(torch.isfinite(states).all()) and bool(torch.isfinite(logits).all()), "Non-finite native states/logits")
        plain, _, _ = api.step(lm, ids[-1], copy.deepcopy(prefix_cache), capture=False)
        require(torch.equal(plain[0, -1], logits), f"{row['id']}: capture changes logits versus the uncaptured greedy path")
        decoded = api.readout(lm, states[-1][None, None, :])[0, -1]
        require(torch.equal(decoded, logits), f"{row['id']}: final-layer readout is not exact")
        raw_top = int(logits.float().argmax().item())
        native_lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        greedy_top = int(native_lp.argmax().item())
        saved = states.to(dtype=torch.float16, device="cpu").contiguous()
        require(bool(torch.isfinite(saved).all()), f"{row['id']}: float16 storage overflows; stop for protocol review, do not drop the item")
        conversion_error = float((saved.float() - states.float().cpu()).abs().max().item())
        logits_hash = hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        norms = states.float().norm(dim=-1).cpu().tolist()
    metadata = {"item_id": row["id"], "split": row["split"], "model": lm.name,
                "prompt_sha256": row["prompt_sha256"], "prompt_token_ids": ids, "prompt_tokens": len(ids),
                "state_shape": list(saved.shape), "state_dtype": "float16", "native_dtype": "bfloat16",
                "raw_logits_argmax": raw_top, "native_greedy_first_token": greedy_top,
                "greedy_matches_raw_argmax": greedy_top == raw_top,
                "raw_top_token_text": lm.tokenizer.decode([raw_top]),
                "raw_top_logprob_float32": float(logits.float().log_softmax(-1)[raw_top].item()),
                "native_greedy_logprob": float(native_lp[greedy_top].item()),
                "baseline_logits_sha256": logits_hash,
                "capture_logits_exact": True, "final_layer_readout_exact": True,
                "native_state_l2_norms": norms, "float16_conversion_max_abs_error": conversion_error,
                "seconds": time.monotonic() - began}
    return saved.numpy(), metadata


def save_record(directory, row, index, binding, array, metadata):
    import numpy as np

    require(array.dtype == np.float16 and bool(np.isfinite(array).all()), "Invalid state array")
    stem = record_stem(row["id"])
    state_path = directory / (stem + ".npy")
    meta_path = directory / (stem + ".json")
    require(not meta_path.exists(), f"Refusing to overwrite a committed record: {meta_path}")
    # The JSON is the commit marker. A .npy orphan left by interruption can safely be replaced.
    tmp = state_path.with_name(state_path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, state_path)
    complete = {**metadata, "index": index, "manifest_sha256": binding, "state_sha256": sha(state_path)}
    complete["record_sha256"] = hashlib.sha256(json_bytes(complete)).hexdigest()
    atomic_json(meta_path, complete)
    return complete


def load_record(directory, row, index, model, shape, binding):
    import numpy as np

    stem = record_stem(row["id"])
    path = directory / (stem + ".npy")
    meta = read_json(directory / (stem + ".json"))
    signed = dict(meta)
    digest = signed.pop("record_sha256")
    require(hashlib.sha256(json_bytes(signed)).hexdigest() == digest, f"Corrupt record metadata: {stem}")
    require(meta["item_id"] == row["id"] and meta["split"] == row["split"] and meta["model"] == model
            and meta["index"] == index and meta["manifest_sha256"] == binding, f"Wrong record identity/binding: {stem}")
    require(meta["prompt_sha256"] == row["prompt_sha256"] and meta["prompt_tokens"] == row["lengths"][model]
            and len(meta["prompt_token_ids"]) == meta["prompt_tokens"], f"Wrong saved prompt: {stem}")
    require(meta["state_shape"] == list(shape) and meta["state_dtype"] == "float16"
            and meta["native_dtype"] == "bfloat16", f"Wrong state metadata: {stem}")
    require(meta["capture_logits_exact"] is True and meta["final_layer_readout_exact"] is True,
            f"Record lacks successful exact checks: {stem}")
    require(path.exists() and sha(path) == meta["state_sha256"], f"Missing/corrupt state: {path}")
    array = np.load(path, allow_pickle=False)
    require(array.dtype == np.float16 and array.shape == tuple(shape) and bool(np.isfinite(array).all()),
            f"Invalid saved state array: {path}")
    return array, meta


def verify_completed_model(out, rows, model, shape, binding):
    import numpy as np

    summary = read_json(out / f"{model}_summary.json")
    path = out / f"{model}.npy"
    require(summary["complete"] is True and summary["n_prompts"] == len(rows)
            and summary["manifest_sha256"] == binding, f"Wrong completed summary: {model}")
    checks = read_json(out / f"{model}_checks.json")
    require(checks["manifest_sha256"] == binding and checks["self_check"]["layers_captured"] == shape[0]
            and checks["self_check"]["state_shape"] == list(shape), f"Missing/wrong model self-check: {model}")
    require(sha(path) == summary["array_sha256"], f"Aggregate array checksum differs: {model}")
    combined = np.load(path, mmap_mode="r", allow_pickle=False)
    require(combined.shape == (len(rows), *shape) and combined.dtype == np.float16,
            f"Wrong aggregate array shape/dtype: {model}")
    directory = out / "records" / model
    require({p.stem for p in directory.glob("*.json")} == {record_stem(r["id"]) for r in rows},
            f"Completed model has missing/extra record IDs: {model}")
    for index, row in enumerate(rows):
        array, _ = load_record(directory, row, index, model, shape, binding)
        require(np.array_equal(combined[index], array), f"Aggregate differs from record {model}:{row['id']}")
    return summary


def aggregate_model(out, rows, model, shape, binding):
    import numpy as np

    if (out / f"{model}_summary.json").exists():
        return verify_completed_model(out, rows, model, shape, binding)
    tmp = out / f"{model}.npy.tmp"
    combined = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(rows), *shape))
    records, split_counts = [], {}
    try:
        for index, row in enumerate(rows):
            array, meta = load_record(out / "records" / model, row, index, model, shape, binding)
            combined[index] = array
            records.append(meta)
            split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1
        combined.flush()
    finally:
        del combined  # Close the memory map before rename, including on Windows.
    with tmp.open("r+b") as f:
        os.fsync(f.fileno())
    path = out / f"{model}.npy"
    os.replace(tmp, path)
    summary = {"model": model, "complete": True, "manifest_sha256": binding, "n_prompts": len(rows),
               "split_counts": split_counts, "shape": [len(rows), *shape], "dtype": "float16",
               "array_sha256": sha(path), "exact_capture_checks": len(records), "exact_readout_checks": len(records),
               "raw_vs_native_greedy_mismatches": sum(not r["greedy_matches_raw_argmax"] for r in records),
               "max_float16_conversion_abs_error": max(r["float16_conversion_max_abs_error"] for r in records),
               "recorded_capture_seconds": sum(r["seconds"] for r in records)}
    atomic_json(out / f"{model}_summary.json", summary)
    return summary


def runtime_info(torch):
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "numpy", "jinja2", "regex")}
    return {"versions": versions, "python": platform.python_version(), "platform": platform.platform(),
            "device": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["lima"], default="lima")
    parser.add_argument("--limit", type=int, help="Pilot only; requires a separate explicit --out")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--local-files-only", action="store_true", help="Refuse model downloads; use existing pinned cache")
    parser.add_argument("--verify-only", action="store_true", help="Check completed outputs on CPU; no model loading or writes")
    args = parser.parse_args()
    default_out = ROOT / "States/lima"
    require(args.limit is None or args.out is not None, "A pilot needs its own explicit --out")
    out = (args.out or default_out).resolve()
    require(args.limit is None or out != default_out.resolve(), "Never run --limit against the full collection output")
    registration = verify_registration(ROOT)
    implementation = implementation_commit(ROOT)
    with (ROOT / "Numerical/lima_prepared_v2/prompts.jsonl").open(encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]
    require(len(all_rows) == 1329, "Registered LIMA preparation has the wrong count")
    rows = select_rows(all_rows, args.limit)
    design = read_json(ROOT / "Numerical/design.json")
    keys = [{"index": index, "item_id": row["id"], "split": row["split"],
             "prompt_sha256": row["prompt_sha256"], "lengths": row["lengths"]} for index, row in enumerate(rows)]
    if args.verify_only:
        existing = read_json(out / "run_manifest.json")
        expected = make_manifest(ROOT, rows, args.limit, registration, implementation, existing["runtime"])
        require(existing == expected, "Output manifest does not match this registered collection")
        require(read_json(out / "keys.json") == keys, "Saved key order differs")
        binding = sha(out / "run_manifest.json")
        summaries = {name: verify_completed_model(out, rows, name,
                     (26, design["models"][name]["hidden_size"]), binding) for name in MODEL_NAMES}
        require(read_json(out / "summary.json") == {"complete": True, "full_dataset_complete": args.limit is None,
                "pilot": args.limit is not None, "n_prompts": len(rows), "manifest_sha256": binding, "models": summaries},
                "Final summary differs")
        print("OK: all collection files verified; no model weights loaded.")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import load_models as api
    import torch

    api.check_versions()
    api.set_determinism()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Run on the BF16-capable study GPU")
    require(torch.cuda.get_device_name() == design["device"], f"Expected {design['device']}")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Unexpected cuBLAS determinism setting")
    runtime = runtime_info(torch)
    baseline = read_json(ROOT / "Runs/gemma_greedy/all/run_manifest.json")
    require(runtime["versions"] == baseline["versions"], "Package versions differ from the registered Gemma greedy run")
    manifest = make_manifest(ROOT, rows, args.limit, registration, implementation, runtime)
    with exclusive_output(out):
        out.mkdir(parents=True, exist_ok=True)
        binding = bind_manifest(out, manifest)
        write_once(out / "keys.json", keys)
        summaries = {}
        already_finished = (out / "summary.json").exists()
        for name in MODEL_NAMES:
            shape = (26, design["models"][name]["hidden_size"])
            directory = out / "records" / name
            if (out / f"{name}_summary.json").exists():
                summaries[name] = verify_completed_model(out, rows, name, shape, binding)
                print(f"{name}: completed output verified; not rerunning model", flush=True)
                continue
            require(not already_finished, "Finished collection is missing a model summary; do not overwrite")
            directory.mkdir(parents=True, exist_ok=True)
            expected_stems = {record_stem(row["id"]) for row in rows}
            require(not {p.stem for p in directory.glob("*.json")} - expected_stems,
                    f"Unexpected record IDs in {directory}")
            print(f"Loading {name}; {len(rows)} registered LIMA prompts -> {out}", flush=True)
            lm = api.load(name, local_files_only=args.local_files_only)
            require(lm.revision_verified, "Model checkpoint revision was not verified")
            check_ids = api.prompt_ids(lm, rows[0]["prompt"], dataset="lima")
            check = {"manifest_sha256": binding, "self_check": api.self_check(lm, check_ids)}
            write_once(out / f"{name}_checks.json", check)
            start, new = time.monotonic(), 0
            for index, row in enumerate(rows):
                path = directory / (record_stem(row["id"]) + ".json")
                if path.exists():
                    _, meta = load_record(directory, row, index, name, shape, binding)
                    require(meta["prompt_token_ids"] == api.prompt_ids(lm, row["prompt"], dataset="lima"),
                            f"Saved prompt IDs differ: {name}:{row['id']}")
                else:
                    array, meta = capture_one(lm, row, api)
                    save_record(directory, row, index, binding, array, meta)
                    new += 1
                if (index + 1) % 25 == 0 or index + 1 == len(rows):
                    elapsed = time.monotonic() - start
                    eta = elapsed / new * (len(rows) - index - 1) if new else 0
                    print(f"{name}: {index+1}/{len(rows)} ({new} new), {elapsed:.0f}s elapsed, ~{eta:.0f}s left", flush=True)
            summaries[name] = aggregate_model(out, rows, name, shape, binding)
            del lm
            gc.collect()
            torch.cuda.empty_cache()
        final = {"complete": True, "full_dataset_complete": args.limit is None,
                 "pilot": args.limit is not None, "n_prompts": len(rows), "manifest_sha256": binding,
                 "models": summaries}
        write_once(out / "summary.json", final)
        print(json.dumps(final, indent=2), flush=True)
        print("OK: LIMA pilot complete." if args.limit else "OK: LIMA collection complete.", flush=True)


if __name__ == "__main__":
    main()
