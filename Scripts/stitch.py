"""Registered Mode A full-replacement patching. No training or item/layer selection.

Pilot: python -I Scripts/stitch.py --limit 2 --out Runs/stitching/pilot2
Main:  python -I Scripts/stitch.py
Optional secondary: --include-secondary --out Runs/stitching/with_secondary
Resume with identical arguments. CPU verification: add --verify-only.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_states import (atomic_json, bind_manifest, exclusive_output, json_bytes, read_json,
                            require, runtime_info, sha, verify_registration, write_once)
from collect_triviaqa import safe_key, verify_frozen_maps
from gemma_greedy import key, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
REPAIR_CONDITIONS = ("gemma_right", "gemma_wrong", "shuffled", "random", "self")


def task_plan(selection, baseline, limit=None, include_secondary=False):
    repair = {}
    for population in (("primary", "secondary") if include_secondary else ("primary",)):
        for row in selection[population]:
            item = row["item_id"]
            if item not in repair:
                repair[item] = {"task_id": "repair__" + item, "kind": "repair", "item_id": item,
                                "question_id": row["question_id"], "wrong_token_id": row["wrong_token_id"],
                                "gemma_wrong_kind": row["gemma_wrong_kind"],
                                "correct_tokens": {}, "donors": {name: row[field] for name, field in
                                (("gemma_right", "gemma_right_key"), ("gemma_wrong", "gemma_wrong_key"), ("shuffled", "shuffled_key"))}}
            require(repair[item]["wrong_token_id"] == row["wrong_token_id"], "Populations disagree on wrong token")
            require(repair[item]["donors"] == {name:row[field] for name,field in
                    (("gemma_right","gemma_right_key"),("gemma_wrong","gemma_wrong_key"),("shuffled","shuffled_key"))},
                    "Populations disagree on assigned donors")
            repair[item]["correct_tokens"][population] = row["correct_token_id"]
    noops = [{"task_id": "noop__" + r["item_id"], "kind": "noop", "item_id": r["item_id"],
              "question_id": r["question_id"], "wrong_token_id": None,
              "correct_tokens": {"map_noop": r["correct_token_id"]}, "donors": {"gemma_right": r["item_id"]}}
             for r in selection["map_noop"]]
    def pilot(rows):
        rows = sorted(rows, key=lambda r: r["item_id"])
        if limit is None:
            return rows
        require(0 < limit < len(rows), "Pilot count must be positive and smaller than each full population")
        longest = max(rows, key=lambda r: len(baseline[r["item_id"]]["prompt_token_ids"]))
        priority, questions = [longest], {longest["question_id"]}
        for row in rows:
            if row["question_id"] not in questions:
                priority.append(row)
                questions.add(row["question_id"])
        priority += [r for r in rows if r["task_id"] not in {v["task_id"] for v in priority}]
        selected = {r["task_id"] for r in priority[:limit]}
        return [r for r in rows if r["task_id"] in selected]
    return pilot(list(repair.values())) + pilot(noops)


def descriptors(design):
    spec = design["intervention"]
    result = [{"id": kind, "kind": kind, "source_layer": None,
               "target_layers": spec["target_layers_matcha_and_same_layer"]} for kind in ("matcha", "same_layer")]
    result += [{"id": f"ridge_s{layer:02d}", "kind": "ridge", "source_layer": layer,
                "target_layers": spec["ridge_target_layers"]} for layer in spec["ridge_source_layers"]]
    return result


def cache_equal(a, b):
    """KV tensors and sequence length for transformers caches; recursive support for toy tests."""
    import torch
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
                and a.device == b.device and torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(cache_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(cache_equal(x, y) for x, y in zip(a, b))
    if hasattr(a, "layers") and hasattr(b, "layers"):
        if len(a.layers) != len(b.layers) or int(a.get_seq_length()) != int(b.get_seq_length()):
            return False
        return all(cache_equal(getattr(x, name, None), getattr(y, name, None))
                   for x, y in zip(a.layers, b.layers) for name in ("keys", "values"))
    if hasattr(a, "to_legacy_cache") and hasattr(b, "to_legacy_cache"):
        return cache_equal(a.to_legacy_cache(), b.to_legacy_cache())
    if a is None or isinstance(a, (int, float, bool, str)):
        return type(a) is type(b) and a == b
    raise RuntimeError(f"Cannot verify cache type {type(a).__name__}")


def patched_step(lm, context, layer, vector, api):
    import torch
    require(1 <= layer <= lm.n_layers, "Layer numbers are 1-based")
    require(tuple(vector.shape) == (1, 1, lm.hidden_size) and vector.dtype == torch.bfloat16,
            "Replacement must have native BF16 shape [1,1,H]")
    require(bool(torch.isfinite(vector).all()), "Non-finite replacement")
    def replace(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        require(hidden.shape == vector.shape and hidden.dtype == vector.dtype and hidden.device == vector.device,
                "Block output and replacement differ in shape/dtype/device")
        new = vector.clone()
        return (new, *output[1:]) if isinstance(output, tuple) else new
    handle = lm.layers[layer - 1].register_forward_hook(replace)
    try:
        with torch.inference_mode():
            logits, _, _ = api.step(lm, context["last"], copy.deepcopy(context["cache"]), capture=False)
    finally:
        handle.remove()
    return logits[0, -1]


def random_vector(reference, item_id, layer):
    import torch
    seed = int.from_bytes(hashlib.sha256(f"42|random|{item_id}|{layer}".encode()).digest()[:8], "little")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(reference.numel(), generator=generator, dtype=torch.float32)
    direction = direction / direction.norm()
    reference = reference.float()
    require(bool(torch.isfinite(reference).all()), "Non-finite mapped correct vector")
    return (direction.to(reference.device).reshape(reference.shape) * reference.norm()).float()


def score(logits, task):
    import torch
    row = logits.float()
    require(bool(torch.isfinite(row).all()), "Non-finite stitched logits")
    top = int(row.argmax().item())
    w = task["wrong_token_id"]
    targets = {}
    for population, c in task["correct_tokens"].items():
        targets[population] = {"correct_token_id": c, "hit": top == c,
            "margin": float((row[c] - row[w]).item()) if w is not None else None,
            "winner": "c" if top == c else ("w" if w is not None and top == w else "other")}
    return {"top_token": top, "targets": targets}


def build_context(lm, task, baseline, stored_state, api):
    import torch
    ids = api.prompt_ids(lm, baseline["question"], dataset="triviaqa")
    require(ids == baseline["prompt_token_ids"], "Target prompt IDs differ from frozen greedy run")
    with torch.inference_mode():
        states, logits, cache = api.last_token_states(lm, ids)
        require(torch.equal(api.readout(lm, states[-1][None, None])[0, -1], logits), "Target readout is not exact")
        expected = baseline["generated_token_ids"][0]
        require(int(logits.float().argmax()) == expected, f"Baseline does not reproduce {task['item_id']}; stop, do not drop")
        if task["kind"] == "repair":
            require(expected == task["wrong_token_id"], "Baseline top is not w")
        else:
            require(expected == task["correct_tokens"]["map_noop"], "Both-right baseline is not c")
        require(bool(torch.isfinite(states).all()) and bool(torch.isfinite(logits).all()), "Non-finite target baseline")
        difference = float((states.float().cpu() - torch.as_tensor(stored_state.copy()).float()).abs().max().item())
    return {"cache": cache, "snapshot": copy.deepcopy(cache), "last": ids[-1], "states": states,
            "logits": logits, "self_trials": {}, "stored_state_max_abs_diff": difference,
            "baseline_logits_sha256": hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()}


def run_descriptor(lm, context, task, descriptor, mapped, gemma_index, api):
    import torch
    conditions = REPAIR_CONDITIONS if task["kind"] == "repair" else ("map_noop",)
    results = {condition: [] for condition in conditions}
    for column, layer in enumerate(descriptor["target_layers"]):
        if layer not in context["self_trials"]:
            native = context["states"][layer - 1][None, None]
            self_logits = patched_step(lm, context, layer, native, api)
            require(torch.equal(self_logits, context["logits"]), f"Self replacement changed logits at layer {layer}")
            context["self_trials"][layer] = {"layer": layer, **score(self_logits, task),
                "replacement_norm": float(native.float().norm()), "injected_norm": float(native.float().norm())}
        correct_key = task["donors"]["gemma_right"]
        reference = torch.tensor(mapped[gemma_index[correct_key], column].copy(), device=lm.device, dtype=torch.float32)
        for condition in conditions:
            if condition == "self":
                results[condition].append(context["self_trials"][layer])
                continue
            if condition == "random":
                vector = random_vector(reference, task["item_id"], layer)
            else:
                donor = correct_key if condition == "map_noop" else task["donors"][condition]
                vector = torch.tensor(mapped[gemma_index[donor], column].copy(), device=lm.device, dtype=torch.float32)
            injected = vector.to(torch.bfloat16).reshape(1, 1, -1)
            logits = patched_step(lm, context, layer, injected, api)
            results[condition].append({"layer": layer, **score(logits, task),
                "replacement_norm": float(vector.norm()), "injected_norm": float(injected.float().norm())})
    require(cache_equal(context["cache"], context["snapshot"]), "Target prefix cache changed")
    with torch.inference_mode():
        again, _, _ = api.step(lm, context["last"], copy.deepcopy(context["cache"]), capture=False)
    require(torch.equal(again[0, -1], context["logits"]), "Fresh unpatched step no longer equals baseline")
    return {"conditions": results, "checks": {"self_exact": True, "cache_unchanged": True, "fresh_baseline_exact": True}}


def validate_inputs(root, states, maps):
    result = subprocess.run([sys.executable, "-I", str(root / "Scripts/collect_triviaqa.py"), "--verify-only",
                             "--out", str(states), "--maps", str(maps)], cwd=root, capture_output=True, text=True)
    require(result.returncode == 0, "TriviaQA verification failed:\n" + result.stdout + result.stderr)
    print(result.stdout.splitlines()[-1], flush=True)
    summary = read_json(states / "summary.json")
    require(summary["full_collection_complete"] and not summary["pilot"], "Stitching requires full TriviaQA collection")
    return verify_frozen_maps(root, maps), read_json(states / "keys.json")


def stitch_commit(root):
    path = "Scripts/stitch.py"
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", path], cwd=root, text=True).strip()
    require(len(commit) == 40 and subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=root)
            == (root / path).read_bytes(), "Commit the unchanged stitch implementation before running")
    return commit


def map_cache(out, maps, source_states, source_keys, descriptor, binding, device):
    import numpy as np
    import torch
    from map_models import load_aligned_map, RidgeBank
    directory = out / "mapped"
    directory.mkdir(exist_ok=True)
    path, marker = directory / (descriptor["id"] + ".npy"), directory / (descriptor["id"] + ".json")
    shape = (len(source_keys), len(descriptor["target_layers"]), 3072)
    if marker.exists():
        meta = read_json(marker)
        require(meta["manifest_sha256"] == binding and meta["descriptor"] == descriptor
                and meta["shape"] == list(shape) and sha(path) == meta["sha256"], "Mapped cache is corrupt or belongs to another run")
        return
    columns = [layer - 1 for layer in descriptor["target_layers"]]
    tmp = path.with_name(path.name + ".tmp")
    output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
    try:
        with torch.inference_mode():
            if descriptor["kind"] == "ridge":
                model = RidgeBank(maps / "ridge", device)
                batch = torch.from_numpy(np.array(source_states, dtype=np.float32)).to(device)
                predicted = model.predict(batch, descriptor["source_layer"])
                require(bool(torch.isfinite(predicted).all()), "Non-finite mapped ridge vectors")
                output[:] = predicted[:, columns].cpu().numpy()
                del model, batch, predicted
            else:
                selection = read_json(maps / "selected.json")["learned"][descriptor["kind"]]
                model = load_aligned_map(maps / "learned" / selection["config_id"] / "best.pt", device)
                for start in range(0, len(source_keys), 32):
                    batch = torch.from_numpy(np.array(source_states[start:start + 32], dtype=np.float32)).to(device)
                    predicted = model(batch)
                    require(bool(torch.isfinite(predicted).all()), "Non-finite learned mapped vectors")
                    output[start:start + len(batch)] = predicted[:, columns].cpu().numpy()
                del model, batch, predicted
        output.flush()
    finally:
        del output
    with tmp.open("r+b") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    atomic_json(marker, {"manifest_sha256": binding, "descriptor": descriptor, "shape": list(shape), "sha256": sha(path)})
    gc.collect()
    torch.cuda.empty_cache()


def record_path(out, descriptor, task):
    return out / "records" / descriptor["id"] / (safe_key(task["task_id"]) + ".json")


def read_record(path, task, descriptor, binding):
    value = read_json(path)
    signed = dict(value)
    digest = signed.pop("record_sha256")
    require(hashlib.sha256(json_bytes(signed)).hexdigest() == digest, f"Corrupt stitching record: {path}")
    require(value["manifest_sha256"] == binding and value["task"] == task and value["descriptor"] == descriptor,
            f"Wrong stitching record identity: {path}")
    require(all(value["checks"].get(name) is True for name in ("self_exact", "cache_unchanged", "fresh_baseline_exact")), "Missing exact checks")
    expected = set(REPAIR_CONDITIONS if task["kind"] == "repair" else ("map_noop",))
    require(set(value["conditions"]) == expected, "Wrong conditions in saved record")
    for condition in expected:
        trials = value["conditions"][condition]
        require([r["layer"] for r in trials] == descriptor["target_layers"], "Missing/wrong layers in saved record")
        for trial in trials:
            require(set(trial["targets"]) == set(task["correct_tokens"]), "Missing target population")
            for population, c in task["correct_tokens"].items():
                target = trial["targets"][population]
                top, w = trial["top_token"], task["wrong_token_id"]
                winner = "c" if top == c else ("w" if w is not None and top == w else "other")
                require(target["correct_token_id"] == c and target["hit"] == (top == c) and target["winner"] == winner,
                        "Saved trial scoring differs")
    return value


def verify_outputs(out, tasks, specs, binding, source_count):
    import numpy as np
    total = 0
    for spec in specs:
        path = out / "mapped" / (spec["id"] + ".npy")
        marker = read_json(path.with_suffix(".json"))
        require(marker["manifest_sha256"] == binding and marker["descriptor"] == spec and sha(path) == marker["sha256"], "Corrupt mapped vectors")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        require(array.shape == (source_count, len(spec["target_layers"]), 3072) and array.dtype == np.float32
                and bool(np.isfinite(array).all()), "Wrong mapped array")
        directory = out / "records" / spec["id"]
        require({p.name for p in directory.glob("*.json")} == {record_path(out,spec,t).name for t in tasks}, "Missing/extra records")
        for task in tasks:
            value = read_record(record_path(out, spec, task), task, spec, binding)
            total += sum(len(rows) for rows in value["conditions"].values())
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, default=ROOT / "States/triviaqa")
    parser.add_argument("--maps", type=Path, default=ROOT / "Maps/lima")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="Pilot count per repair/no-op group; separate --out required")
    parser.add_argument("--include-secondary", action="store_true", help="Optional exploratory set; separate explicit --out required")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    default = ROOT / "Runs/stitching/mode_a"
    out, states, maps = (args.out or default).resolve(), args.states.resolve(), args.maps.resolve()
    require((args.limit is None and not args.include_secondary) or (args.out is not None and out != default.resolve()),
            "Pilots/secondary runs require a separate explicit --out")
    registration = verify_registration(ROOT)
    frozen, keys = validate_inputs(ROOT, states, maps)
    design, selection = read_json(ROOT / "Numerical/design.json"), read_json(ROOT / "Numerical/eval_items.json")
    baseline = {key(r): r for r in read_jsonl(ROOT / "Inputs/ministral/greedy_responses.jsonl")}
    tasks, specs = task_plan(selection, baseline, args.limit, args.include_secondary), descriptors(design)
    implementation = stitch_commit(ROOT)
    if args.verify_only:
        runtime = read_json(out / "run_manifest.json")["runtime"]
    else:
        import load_models as api
        import torch
        api.check_versions(); api.set_determinism()
        torch.set_num_threads(1)
        require(torch.cuda.is_available() and torch.cuda.get_device_name() == design["device"], "Use RTX 4000 Ada")
        runtime = runtime_info(torch)
        runtime["cpu_threads"] = torch.get_num_threads()
        require(runtime["versions"] == read_json(states / "run_manifest.json")["runtime"]["versions"], "Versions differ from collection")
        require(runtime["cublas_workspace_config"] == ":4096:8", "Wrong cuBLAS setting")
    manifest = {"schema_version": 1, "mode": "A", "registration_commit": registration, "implementation_commit": implementation,
                "runtime": runtime, "pilot": args.limit is not None, "limit_per_group": args.limit,
                "include_secondary": args.include_secondary, "tasks": tasks, "descriptors": specs,
                "mapping_batches": {"learned":32, "ridge":len(keys["gemma"])}, "source_keys":keys["gemma"],
                "frozen_maps": frozen, "protocol": design["intervention"],
                "input_sha256": {"states/"+name:sha(states/name) for name in
                    ("gemma.npy","ministral.npy","keys.json","run_manifest.json","summary.json")},
                "source_sha256": {name:sha(ROOT/name) for name in ("Numerical/design.json","Numerical/eval_items.json",
                    "Numerical/frozen_maps.json","Scripts/stitch.py","Scripts/map_models.py","Scripts/load_models.py",
                    "Scripts/collect_states.py","Scripts/collect_triviaqa.py")}}
    if args.verify_only:
        require(read_json(out/"run_manifest.json") == manifest, "Stitching manifest differs")
        binding = sha(out/"run_manifest.json")
        total = verify_outputs(out,tasks,specs,binding,len(keys["gemma"]))
        final = read_json(out/"summary.json")
        require(final["complete"] and final["manifest_sha256"] == binding and final["recorded_trials"] == total, "Incomplete final summary")
        print("OK: all Mode A records and mapped vectors verified; no GPU used.")
        return
    import numpy as np
    import torch
    with exclusive_output(out):
        out.mkdir(parents=True,exist_ok=True)
        binding = bind_manifest(out,manifest)
        if (out/"summary.json").exists():
            total = verify_outputs(out,tasks,specs,binding,len(keys["gemma"]))
            final = read_json(out/"summary.json")
            require(final["complete"] and final["manifest_sha256"] == binding and final["recorded_trials"] == total,
                    "Finished run summary differs")
            print("OK: finished Mode A run verified; nothing rerun.")
            return
        source = np.load(states/"gemma.npy",mmap_mode="r",allow_pickle=False)
        for spec in specs:
            print(f"Preparing/verifying frozen mapped vectors: {spec['id']}",flush=True)
            map_cache(out,maps,source,keys["gemma"],spec,binding,"cuda")
        gemma_index = {r["item_id"]:r["index"] for r in keys["gemma"]}
        target_index = {r["item_id"]:r["index"] for r in keys["ministral"]}
        target = np.load(states/"ministral.npy",mmap_mode="r",allow_pickle=False)
        mapped = {s["id"]:np.load(out/"mapped"/(s["id"]+".npy"),mmap_mode="r",allow_pickle=False) for s in specs}
        lm = api.load("ministral",local_files_only=args.local_files_only)
        require(lm.revision_verified,"Target model revision not verified")
        print("self_check:",api.self_check(lm,api.prompt_ids(lm,baseline[tasks[0]["item_id"]]["question"])),flush=True)
        new, start = 0,time.monotonic()
        for i,task in enumerate(tasks):
            context = None
            previous_baselines = set()
            for spec in specs:
                path = record_path(out,spec,task)
                if path.exists():
                    previous = read_record(path,task,spec,binding)
                    previous_baselines.add(previous["baseline_logits_sha256"])
                    require(len(previous_baselines) == 1, "Saved map records disagree on the target baseline")
                    if context is not None:
                        require(context["baseline_logits_sha256"] in previous_baselines, "Baseline changed during resumed target")
                    continue
                if context is None:
                    context = build_context(lm,task,baseline[task["item_id"]],target[target_index[task["item_id"]]],api)
                    require(not previous_baselines or context["baseline_logits_sha256"] in previous_baselines,
                            "Current baseline differs from earlier records for this target")
                began = time.monotonic()
                result = run_descriptor(lm,context,task,spec,mapped[spec["id"]],gemma_index,api)
                value = {"manifest_sha256":binding,"task":task,"descriptor":spec,
                         "baseline":score(context["logits"],task),"baseline_logits_sha256":context["baseline_logits_sha256"],
                         "stored_target_max_abs_diff":context["stored_state_max_abs_diff"],"seconds":time.monotonic()-began,**result}
                value["record_sha256"] = hashlib.sha256(json_bytes(value)).hexdigest()
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(path,value)
                new += 1
            del context
            elapsed = time.monotonic()-start
            if (i+1)%5 == 0 or i+1 == len(tasks):
                print(f"Mode A: {i+1}/{len(tasks)} targets ({new} new map-target records), {elapsed:.0f}s elapsed",flush=True)
        total = verify_outputs(out,tasks,specs,binding,len(keys["gemma"]))
        final = {"complete":True,"mode":"A","pilot":args.limit is not None,"include_secondary":args.include_secondary,
                 "manifest_sha256":binding,"n_targets":len(tasks),"n_map_target_records":len(tasks)*len(specs),
                 "recorded_trials":total,"checks":"self exact; prefix cache unchanged; fresh baseline exact for every completed record"}
        atomic_json(out/"summary.json",final)
        print(json.dumps(final,indent=2),flush=True)
        print("OK: Mode A pilot complete." if args.limit else "OK: Mode A stitching complete.",flush=True)


if __name__ == "__main__":
    main()
