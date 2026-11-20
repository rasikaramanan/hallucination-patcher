"""Collect registered TriviaQA last-prompt-token states after freezing LIMA-trained maps.

Pilot: python -I Scripts/collect_triviaqa.py --limit 6 --out States/triviaqa_pilot_6
Full:  python -I Scripts/collect_triviaqa.py
Verify on CPU: python -I Scripts/collect_triviaqa.py --verify-only
No answers generated, no map fitting, no dropping prompts on reproduction failures.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_states import (atomic_json, bind_manifest, exclusive_output, json_bytes, read_json,
                            require, runtime_info, sha, verify_registration, write_once)
from gemma_greedy import key, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("gemma", "ministral")


def safe_key(item_id):
    require(bool(re.fullmatch(r"[A-Za-z0-9_]+", item_id)), f"Unsafe item ID: {item_id}")
    return item_id


def verify_frozen_maps(root, maps):
    frozen = read_json(root / "Numerical/frozen_maps.json")
    require(frozen["selection_split"] == "LIMA validation only", "Maps were not selected on validation")
    for name, digest in frozen["inference_artifact_sha256"].items():
        path = (maps / name).resolve()
        require(path.is_relative_to(maps.resolve()) and sha(path) == digest, f"Frozen map artifact differs: {name}")
    require(sha(maps / "summary.json") == frozen["training_summary_sha256"], "Training summary changed since map freeze")
    selection = read_json(maps / "selected.json")
    require(selection["learned"] == frozen["selected"] and selection["official_test_seen_for_selection"] is False,
            "Map selection changed after freeze")
    training = read_json(maps / "run_manifest.json")
    require(training["pilot"] is False and sha(maps / "run_manifest.json") == frozen["training_manifest_sha256"],
            "Need frozen full map run")
    for name in ("Scripts/map_models.py", "Scripts/train_maps.py"):
        require(sha(root / name) == training["source_sha256"][name], f"Frozen map implementation changed: {name}")
    return frozen


def collector_commit(root):
    paths = ["Scripts/collect_triviaqa.py", "Numerical/frozen_maps.json"]
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", *paths], cwd=root, text=True).strip()
    require(len(commit) == 40, "Commit the collector and map freeze before TriviaQA collection")
    for path in paths:
        require(subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=root) == (root / path).read_bytes(),
                f"Uncommitted collector or map-freeze change: {path}")
    return commit


def choose_keys(keys, baseline, model, selection, limit):
    if limit is None:
        return keys
    require(0 < limit < len(keys), "Pilot limit must be positive and smaller than the full registered set")
    priority = [max(keys, key=lambda k: len(baseline[k]["prompt_token_ids"]))]
    first = selection["primary"][0]
    representatives = [first["item_id"]]
    if model == "gemma":
        representatives += [first["gemma_wrong_key"], first["shuffled_key"]]
    representatives += [selection["map_noop"][0]["item_id"], selection["secondary"][0]["item_id"]]
    for k in representatives + keys:
        if k in keys and k not in priority:
            priority.append(k)
    chosen = set(priority[:limit])
    return [k for k in keys if k in chosen]


def make_keys(rows, model):
    return [{"index": i, "item_id": key(row), "question_id": row["question_id"],
             "variant_id": row["variant_id"], "model": model,
             "prompt_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
             "prompt_tokens": len(row["prompt_token_ids"]), "expected_first_token": row["generated_token_ids"][0]}
            for i, row in enumerate(rows)]


def make_manifest(root, rows, limit, registration, implementation, runtime, frozen):
    design = read_json(root / "Numerical/design.json")
    return {"schema_version": 1, "dataset": "triviaqa", "registration_commit": registration,
            "implementation_commit": implementation, "models": design["models"], "runtime": runtime,
            "pilot": limit is not None, "limit_per_model": limit,
            "keys": {name: [key(row) for row in rows[name]] for name in MODELS},
            "n_selected": {name: len(rows[name]) for name in MODELS},
            "execution": design["execution"], "collection": design["collection"],
            "pilot_selection": "Longest per model plus fixed first primary/donor/no-op/secondary examples, then registered order",
            "frozen_maps": frozen,
            "input_sha256": {name: sha(root / name) for name in
                ("Numerical/design.json", "Numerical/eval_items.json", "Numerical/frozen_maps.json",
                 "Runs/gemma_greedy/all/responses.jsonl", "Runs/gemma_greedy/all/run_manifest.json",
                 "Inputs/ministral/greedy_responses.jsonl", "Inputs/ministral/experiment_settings.json")},
            "code_sha256": {name: sha(root / "Scripts" / name) for name in
                            ("collect_triviaqa.py", "collect_states.py", "load_models.py")},
            "reproduction_policy": "Exact saved prompt IDs and saved greedy first token must reproduce for every item; stop on failure, no dropping or reselection"}


def capture_one(lm, baseline, api):
    import torch

    item_id = key(baseline)
    ids = api.prompt_ids(lm, baseline["question"], dataset="triviaqa")
    require(ids == baseline["prompt_token_ids"], f"{lm.name}:{item_id}: prompt IDs differ from frozen greedy run")
    require(1 < len(ids) <= 1024, "TriviaQA cap must remain 1024; never truncate")
    expected = baseline["generated_token_ids"][0]
    began = time.monotonic()
    with torch.inference_mode():
        states, logits, cache = api.last_token_states(lm, ids)
        require(tuple(states.shape) == (lm.n_layers, lm.hidden_size), "Wrong hidden-state dimensions")
        require(states.dtype == logits.dtype == torch.bfloat16, "Native states/logits must be BF16")
        require(bool(torch.isfinite(states).all()) and bool(torch.isfinite(logits).all()), "Non-finite native states/logits")
        plain, _, _ = api.step(lm, ids[-1], copy.deepcopy(cache), capture=False)
        require(torch.equal(plain[0, -1], logits), f"{item_id}: capture changes logits")
        readout = api.readout(lm, states[-1][None, None, :])[0, -1]
        require(torch.equal(readout, logits), f"{item_id}: final-layer readout is not exact")
        raw_top = int(logits.float().argmax().item())
        native_lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        native_top = int(native_lp.argmax().item())
        require(raw_top == native_top == expected,
                f"{lm.name}:{item_id}: expected greedy first token {expected}, got raw {raw_top}/native {native_top}; stop, do not drop the item")
        saved = states.to(dtype=torch.float16, device="cpu").contiguous()
        require(bool(torch.isfinite(saved).all()), f"{item_id}: float16 storage overflow; stop for protocol review")
        error = float((saved.float() - states.float().cpu()).abs().max().item())
        metadata = {"schema_version": 1, "item_id": item_id, "model": lm.name,
                    "prompt_sha256": hashlib.sha256(baseline["question"].encode()).hexdigest(),
                    "prompt_token_ids": ids, "expected_first_token": expected,
                    "raw_top_token": raw_top, "native_greedy_first_token": native_top,
                    "first_token_reproduced": True, "capture_logits_exact": True, "final_layer_readout_exact": True,
                    "state_shape": list(saved.shape), "state_dtype": "float16", "native_dtype": "bfloat16",
                    "baseline_logits_sha256": hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                    "native_state_l2_norms": states.float().norm(dim=-1).cpu().tolist(),
                    "float16_conversion_max_abs_error": error, "seconds": time.monotonic() - began}
    return saved.numpy(), metadata


def save_record(directory, baseline, index, binding, array, metadata):
    import numpy as np

    stem = safe_key(key(baseline))
    payload, marker = directory / (stem + ".npy"), directory / (stem + ".json")
    require(not marker.exists(), f"Refusing to overwrite a committed record: {stem}")
    require(array.dtype == np.float16 and bool(np.isfinite(array).all()), "Invalid state array")
    tmp = payload.with_name(payload.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, payload)
    value = {**metadata, "index": index, "manifest_sha256": binding, "state_sha256": sha(payload)}
    value["record_sha256"] = hashlib.sha256(json_bytes(value)).hexdigest()
    atomic_json(marker, value)


def load_record(directory, baseline, index, model, shape, binding):
    import numpy as np

    stem = safe_key(key(baseline))
    payload = directory / (stem + ".npy")
    metadata = read_json(directory / (stem + ".json"))
    signed = dict(metadata)
    digest = signed.pop("record_sha256")
    require(hashlib.sha256(json_bytes(signed)).hexdigest() == digest, f"Corrupt metadata: {stem}")
    require(metadata["item_id"] == stem and metadata["model"] == model and metadata["index"] == index
            and metadata["manifest_sha256"] == binding, f"Wrong record binding: {stem}")
    require(metadata["prompt_token_ids"] == baseline["prompt_token_ids"] and
            metadata["prompt_sha256"] == hashlib.sha256(baseline["question"].encode()).hexdigest(), f"Wrong saved prompt: {stem}")
    require(metadata["expected_first_token"] == metadata["raw_top_token"] == metadata["native_greedy_first_token"]
            == baseline["generated_token_ids"][0], f"Wrong first-token reproduction: {stem}")
    require(all(metadata[name] is True for name in
                ("first_token_reproduced", "capture_logits_exact", "final_layer_readout_exact")), f"Failed checks in record: {stem}")
    require(metadata["state_shape"] == list(shape) and metadata["state_dtype"] == "float16"
            and metadata["native_dtype"] == "bfloat16", f"Wrong state metadata: {stem}")
    require(sha(payload) == metadata["state_sha256"], f"Corrupt state payload: {stem}")
    array = np.load(payload, allow_pickle=False)
    require(array.shape == tuple(shape) and array.dtype == np.float16 and bool(np.isfinite(array).all()), f"Invalid state array: {stem}")
    return array, metadata


def completed_model(out, rows, model, shape, binding):
    import numpy as np

    summary = read_json(out / f"{model}_summary.json")
    require(summary["complete"] is True and summary["manifest_sha256"] == binding
            and summary["n_prompts"] == len(rows), f"Wrong model summary: {model}")
    checks = read_json(out / f"{model}_checks.json")
    require(checks["manifest_sha256"] == binding and checks["self_check"]["state_shape"] == list(shape)
            and checks["self_check"]["layers_captured"] == shape[0], f"Wrong self-check: {model}")
    path, directory = out / f"{model}.npy", out / "records" / model
    require(sha(path) == summary["array_sha256"], f"Corrupt aggregate: {model}")
    combined = np.load(path, mmap_mode="r", allow_pickle=False)
    require(combined.shape == (len(rows), *shape) and combined.dtype == np.float16, f"Wrong aggregate dimensions: {model}")
    require({p.stem for p in directory.glob("*.json")} == {key(r) for r in rows}, f"Missing/extra records: {model}")
    for i, row in enumerate(rows):
        saved, _ = load_record(directory, row, i, model, shape, binding)
        require(np.array_equal(saved, combined[i]), f"Aggregate/record mismatch: {model}:{key(row)}")
    return summary


def aggregate(out, rows, model, shape, binding):
    import numpy as np

    if (out / f"{model}_summary.json").exists():
        return completed_model(out, rows, model, shape, binding)
    tmp = out / f"{model}.npy.tmp"
    combined = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(rows), *shape))
    metadata = []
    try:
        for i, row in enumerate(rows):
            array, record = load_record(out / "records" / model, row, i, model, shape, binding)
            combined[i] = array
            metadata.append(record)
        combined.flush()
    finally:
        del combined
    with tmp.open("r+b") as f:
        os.fsync(f.fileno())
    path = out / f"{model}.npy"
    os.replace(tmp, path)
    summary = {"complete": True, "model": model, "manifest_sha256": binding, "n_prompts": len(rows),
               "shape": [len(rows), *shape], "dtype": "float16", "array_sha256": sha(path),
               "exact_capture_checks": len(rows), "exact_readout_checks": len(rows),
               "first_token_reproduced": len(rows), "first_token_mismatches": 0,
               "max_float16_conversion_abs_error": max(r["float16_conversion_max_abs_error"] for r in metadata),
               "recorded_capture_seconds": sum(r["seconds"] for r in metadata)}
    atomic_json(out / f"{model}_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=ROOT / "Maps/lima")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="Pilot count per model; requires separate --out")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Verify complete outputs on CPU, without writes")
    args = parser.parse_args()
    out = (args.out or ROOT / "States/triviaqa").resolve()
    require(args.limit is None or args.out is not None, "Pilot requires a separate explicit --out")
    require(args.limit is None or out != (ROOT / "States/triviaqa").resolve(), "Pilot cannot use full-run destination")
    registration = verify_registration(ROOT)
    frozen = verify_frozen_maps(ROOT, args.maps.resolve())
    implementation = collector_commit(ROOT)
    selection, design = read_json(ROOT / "Numerical/eval_items.json"), read_json(ROOT / "Numerical/design.json")
    paths = {"gemma": ROOT / "Runs/gemma_greedy/all/responses.jsonl",
             "ministral": ROOT / "Inputs/ministral/greedy_responses.jsonl"}
    baselines = {name: {key(r): r for r in read_jsonl(paths[name])} for name in MODELS}
    chosen = {name: choose_keys(selection["required_state_keys"][name], baselines[name], name, selection, args.limit) for name in MODELS}
    rows = {name: [baselines[name][k] for k in chosen[name]] for name in MODELS}
    keys = {name: make_keys(rows[name], name) for name in MODELS}
    if args.verify_only:
        existing = read_json(out / "run_manifest.json")
        expected = make_manifest(ROOT, rows, args.limit, registration, implementation, existing["runtime"], frozen)
        require(existing == expected and read_json(out / "keys.json") == keys, "Saved collection contract differs")
        binding = sha(out / "run_manifest.json")
        summaries = {name: completed_model(out, rows[name], name, (26, design["models"][name]["hidden_size"]), binding) for name in MODELS}
        require(read_json(out / "summary.json") == {"complete": True, "full_collection_complete": args.limit is None,
                "dataset": "triviaqa", "pilot": args.limit is not None, "manifest_sha256": binding, "models": summaries},
                "Final collection summary differs")
        print("OK: TriviaQA collection verified; no model weights loaded.")
        return
    import load_models as api
    import torch
    api.check_versions()
    api.set_determinism()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Use the study GPU")
    require(torch.cuda.get_device_name() == design["device"], f"Expected {design['device']}")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Unexpected cuBLAS determinism setting")
    runtime = runtime_info(torch)
    old = read_json(ROOT / "Runs/gemma_greedy/all/run_manifest.json")
    require(runtime["versions"] == old["versions"], "Package versions differ from frozen greedy run")
    manifest = make_manifest(ROOT, rows, args.limit, registration, implementation, runtime, frozen)
    with exclusive_output(out):
        out.mkdir(parents=True, exist_ok=True)
        binding = bind_manifest(out, manifest)
        write_once(out / "keys.json", keys)
        already_finished = (out / "summary.json").exists()
        summaries = {}
        for name in MODELS:
            shape = (26, design["models"][name]["hidden_size"])
            if (out / f"{name}_summary.json").exists():
                summaries[name] = completed_model(out, rows[name], name, shape, binding)
                print(f"{name}: finished collection verified; model not rerun", flush=True)
                continue
            require(not already_finished, "Finished run missing a model summary; do not overwrite")
            directory = out / "records" / name
            directory.mkdir(parents=True, exist_ok=True)
            require(not {p.stem for p in directory.glob("*.json")} - set(chosen[name]), f"Unexpected record IDs: {name}")
            print(f"Loading {name} for {len(rows[name])} registered TriviaQA prompts", flush=True)
            lm = api.load(name, local_files_only=args.local_files_only)
            require(lm.revision_verified, "Model revision was not verified")
            first_ids = api.prompt_ids(lm, rows[name][0]["question"], dataset="triviaqa")
            write_once(out / f"{name}_checks.json", {"manifest_sha256": binding, "self_check": api.self_check(lm, first_ids)})
            start, new = time.monotonic(), 0
            for i, row in enumerate(rows[name]):
                marker = directory / (safe_key(key(row)) + ".json")
                if marker.exists():
                    load_record(directory, row, i, name, shape, binding)
                    require(api.prompt_ids(lm, row["question"], dataset="triviaqa") == row["prompt_token_ids"],
                            f"Saved prompt IDs differ from current tokenizer: {name}:{key(row)}")
                else:
                    array, metadata = capture_one(lm, row, api)
                    save_record(directory, row, i, binding, array, metadata)
                    new += 1
                if (i+1) % 25 == 0 or i+1 == len(rows[name]):
                    elapsed = time.monotonic() - start
                    eta = elapsed / new * (len(rows[name])-i-1) if new else 0
                    print(f"{name}: {i+1}/{len(rows[name])} ({new} new), {elapsed:.0f}s elapsed, ~{eta:.0f}s left", flush=True)
            summaries[name] = aggregate(out, rows[name], name, shape, binding)
            del lm
            gc.collect()
            torch.cuda.empty_cache()
        final = {"complete": True, "full_collection_complete": args.limit is None, "dataset": "triviaqa",
                 "pilot": args.limit is not None, "manifest_sha256": binding, "models": summaries}
        write_once(out / "summary.json", final)
        print(json.dumps(final, indent=2), flush=True)
        print("OK: TriviaQA pilot complete." if args.limit else "OK: TriviaQA collection complete.", flush=True)


if __name__ == "__main__":
    main()
