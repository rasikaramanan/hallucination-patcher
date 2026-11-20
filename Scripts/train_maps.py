"""Train registered LIMA alignment maps (MATCHA, same-layer, ridge), then evaluate.

Pilot: python -I Scripts/train_maps.py --pilot --out Maps/lima_pilot
Full:  python -I Scripts/train_maps.py
Default: Maps/lima. No base-model weights are loaded. Exact epoch/source-layer resume.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from map_models import (LayerMap, LayerNormalizer, fit_statistics, layer_metrics, load_aligned_map,
                        require, ridge_fit_source, ridge_predict_source)
from collect_states import (atomic_json, bind_manifest, exclusive_output, json_bytes, read_json,
                            runtime_info, sha, verify_registration, write_once)

ROOT = Path(__file__).resolve().parents[1]


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def atomic_torch(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def lr_factor(step, total_steps):
    """step is 1-based: warmup reaches one; the final planned update reaches zero."""
    warmup = max(1, math.ceil(total_steps * 0.1))
    if step <= warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))


def validation_mse(model, x, y, batch_size):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            error = model(x[start:start + batch_size]) - y[start:start + batch_size]
            total += float(error.square().sum(dtype=torch.float64).item())
    value = total / y.numel()
    require(math.isfinite(value), "Non-finite validation MSE")
    return value


def train_configuration(directory, kind, architecture, learning_rate, settings, normalization,
                        x_train, y_train, x_validation, y_validation, binding, on_epoch=None):
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "complete.json"
    if complete_path.exists():
        complete = read_json(complete_path)
        require(complete["manifest_sha256"] == binding, "Configuration belongs to another manifest")
        require(sha(directory / "best.pt") == complete["best_sha256"] and
                sha(directory / complete["resume_file"]) == complete["resume_sha256"] and
                sha(directory / "resume.json") == complete["resume_cursor_sha256"], "Completed configuration is corrupt")
        return complete
    device = x_train.device
    set_seed(settings["seed"])
    model = LayerMap(**architecture).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=tuple(settings["betas"]),
                                 eps=settings["eps"], weight_decay=settings["weight_decay"], foreach=False, fused=False)
    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    batch_size = settings["batch_size"]
    total_steps = math.ceil(len(x_train) / batch_size) * settings["max_epochs"]
    next_epoch, global_step, best_loss, best_epoch, stale = 0, 0, math.inf, -1, 0
    history, best_state = [], None
    cursor_path = directory / "resume.json"
    if cursor_path.exists():
        cursor = read_json(cursor_path)
        require(cursor["file"] in ("resume_0.pt", "resume_1.pt"), "Invalid resume checkpoint name")
        resume_path = directory / cursor["file"]
        require(sha(resume_path) == cursor["sha256"], "Resume checkpoint checksum differs")
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        require(saved["manifest_sha256"] == binding and saved["architecture"] == architecture
                and saved["learning_rate"] == learning_rate and saved["settings"] == settings,
                "Resume checkpoint/configuration mismatch")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["shuffle_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        next_epoch, global_step = saved["next_epoch"], saved["global_step"]
        best_loss, best_epoch, stale = saved["best_loss"], saved["best_epoch"], saved["stale"]
        history, best_state = saved["history"], saved["best_state"]
    for epoch in range(next_epoch, settings["max_epochs"]):
        if stale >= settings["early_stopping_patience_epochs"]:
            break
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        train_total = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(x_train[indices])
            loss = (predicted - y_train[indices]).square().mean()
            require(bool(torch.isfinite(loss)), "Non-finite training loss")
            loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    "Non-finite map gradient; do not silently skip updates")
            rate = learning_rate * lr_factor(global_step + 1, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
            global_step += 1
            train_total += float(loss.item()) * len(indices)
        val_loss = validation_mse(model, x_validation, y_validation, batch_size)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = cpu_copy(model.state_dict())
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "train_mse": train_total / len(x_train),
                        "validation_mse": val_loss, "last_learning_rate": rate})
        checkpoint = {"schema_version": 1, "manifest_sha256": binding, "kind": kind,
                      "architecture": architecture, "learning_rate": learning_rate, "settings": settings,
                      "state_dict": cpu_copy(model.state_dict()), "optimizer": cpu_copy(optimizer.state_dict()),
                      "shuffle_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                      "next_epoch": epoch + 1, "global_step": global_step, "best_loss": best_loss,
                      "best_epoch": best_epoch, "best_state": best_state, "stale": stale, "history": history}
        # Two slots plus an atomic cursor: interruption after writing a new slot but before
        # publishing the cursor leaves the previous committed epoch intact.
        resume_path = directory / f"resume_{epoch % 2}.pt"
        atomic_torch(resume_path, checkpoint)
        atomic_json(cursor_path, {"file": resume_path.name, "sha256": sha(resume_path)})
        if on_epoch:
            on_epoch(history[-1])  # After atomic save, so even interruption in logging is resumable.
    require(best_state is not None, "No successful training epoch")
    atomic_torch(directory / "best.pt", {"schema_version": 1, "kind": kind, "manifest_sha256": binding,
                 "architecture": architecture, "state_dict": best_state, "normalization": normalization,
                 "learning_rate": learning_rate, "best_validation_mse": best_loss, "best_epoch": best_epoch + 1})
    complete = {"complete": True, "kind": kind, "manifest_sha256": binding,
                "best_validation_mse": best_loss, "best_epoch": best_epoch + 1, "epochs_run": len(history),
                "best_sha256": sha(directory / "best.pt"), "resume_file": resume_path.name,
                "resume_sha256": sha(resume_path), "resume_cursor_sha256": sha(cursor_path), "history": history}
    atomic_json(complete_path, complete)
    return complete


def configurations(design, pilot=False):
    dims = design["models"]
    common = {"source_layers": dims["gemma"]["layers"], "target_layers": dims["ministral"]["layers"],
              "source_hidden": dims["gemma"]["hidden_size"], "target_hidden": dims["ministral"]["hidden_size"],
              "ff_width": 512, "key_hidden": design["maps"]["matcha"]["query_shape"][1]}
    result = []
    temperatures = design["maps"]["matcha"]["temperature_grid"][:1] if pilot else design["maps"]["matcha"]["temperature_grid"]
    for t in temperatures:
        rates = design["maps"]["matcha"]["learning_rate_grid"][:1] if pilot else design["maps"]["matcha"]["learning_rate_grid"]
        for rate in rates:
            result.append({"id": f"matcha_T{t}_lr{rate:g}", "kind": "matcha", "learning_rate": rate,
                           "architecture": {**common, "same_layer": False, "temperature": float(t)}})
    rates = design["maps"]["same_layer"]["learning_rate_grid"][:1] if pilot else design["maps"]["same_layer"]["learning_rate_grid"]
    for rate in rates:
        result.append({"id": f"same_layer_lr{rate:g}", "kind": "same_layer", "learning_rate": rate,
                       "architecture": {**common, "same_layer": True, "temperature": 1.0}})
    return result


def validate_collection(root, states):
    result = subprocess.run([sys.executable, "-I", str(root / "Scripts/collect_states.py"), "--verify-only", "--out", str(states)],
                            cwd=root, capture_output=True, text=True)
    require(result.returncode == 0, "Collection verification failed:\n" + result.stdout + result.stderr)
    print(result.stdout.splitlines()[-1], flush=True)
    summary, manifest, keys = read_json(states / "summary.json"), read_json(states / "run_manifest.json"), read_json(states / "keys.json")
    require(summary["full_dataset_complete"] and not summary["pilot"] and len(keys) == 1329,
            "Training needs the completed full LIMA collection, not a pilot")
    split = {name: [r["index"] for r in keys if r["split"] == name] for name in ("train", "validation", "test")}
    require({k: len(v) for k, v in split.items()} == {"train": 926, "validation": 103, "test": 300}, "Wrong map splits")
    return manifest, split


def trainer_commit(root):
    paths = ["Scripts/train_maps.py", "Scripts/map_models.py"]
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", *paths], cwd=root, text=True).strip()
    require(len(commit) == 40, "Commit the trainer before a GPU map run")
    for path in paths:
        require(subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=root) == (root / path).read_bytes(),
                f"Trainer differs from committed implementation: {path}")
    return commit


def train_ridge(out, x_train, y_train, x_val, y_val, normalization, sources, penalties, binding):
    directory = out / "ridge"
    directory.mkdir(exist_ok=True)
    shared_path = directory / "shared.pt"
    shared_marker = directory / "shared.json"
    if shared_marker.exists():
        marker = read_json(shared_marker)
        require(marker["manifest_sha256"] == binding and sha(shared_path) == marker["sha256"], "Corrupt ridge shared checkpoint")
    else:
        atomic_torch(shared_path, {"schema_version": 1, "manifest_sha256": binding, "normalization": normalization,
                     "x_train": x_train.double().cpu(), "y_train": y_train.double().cpu()})
        atomic_json(shared_marker, {"manifest_sha256": binding, "sha256": sha(shared_path)})
    results = []
    for layer in sources:
        path, marker_path = directory / f"source_{layer:02d}.pt", directory / f"source_{layer:02d}.json"
        if marker_path.exists():
            marker = read_json(marker_path)
            require(marker["manifest_sha256"] == binding and sha(path) == marker["sha256"], f"Corrupt ridge source {layer}")
        else:
            factor = ridge_fit_source(x_train[:, layer - 1], y_train, x_val[:, layer - 1], y_val, penalties)
            atomic_torch(path, {"schema_version": 1, "manifest_sha256": binding, "source_layer": layer, **cpu_copy(factor)})
            marker = {"source_layer": layer, "manifest_sha256": binding, "sha256": sha(path),
                      "selected_penalties": factor["selected_penalties"].cpu().tolist(),
                      "selected_validation_mse": factor["selected_validation_mse"].cpu().tolist()}
            atomic_json(marker_path, marker)
        results.append(marker)
        print(f"ridge: source layer {layer}/{sources[-1]} fitted and saved", flush=True)
    return {"shared_sha256": sha(shared_path), "sources": results}


def predict_learned(model, x_raw, batch_size=32):
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(x_raw), batch_size):
            predictions.append(model(x_raw[start:start + batch_size]))
    return torch.cat(predictions)


def evaluate(out, states, indices, selected, ridge_sources, device, binding, pilot):
    existing_path = out / "map_eval.json"
    marker_path = out / "map_eval_complete.json"
    if marker_path.exists():
        marker = read_json(marker_path)
        require(marker["manifest_sha256"] == binding and sha(existing_path) == marker["sha256"], "Corrupt completed evaluation")
        existing = read_json(existing_path)
        require(existing["manifest_sha256"] == binding and existing["pilot"] == pilot, "Evaluation belongs to another run")
        return existing
    x_array = np.load(states / "gemma.npy", mmap_mode="r", allow_pickle=False)
    y_array = np.load(states / "ministral.npy", mmap_mode="r", allow_pickle=False)
    # Official test indices enter numerical evaluation only here, after all map selections finish.
    x = torch.from_numpy(np.asarray(x_array[indices], dtype=np.float32)).to(device)
    y = torch.from_numpy(np.asarray(y_array[indices], dtype=np.float32)).to(device)
    result = {"schema_version": 1, "manifest_sha256": binding, "pilot": pilot,
              "evaluation_split": "validation_pilot_only" if pilot else "official_LIMA_test",
              "n_prompts": len(indices), "space": "Denormalized raw target space",
              "retrieval_tie_order": "Registered array order within the evaluation split",
              "learned": {}, "ridge": []}
    for kind, choice in selected.items():
        path = out / "learned" / choice["config_id"] / "best.pt"
        require(sha(path) == choice["best_sha256"], f"Selected checkpoint changed: {kind}")
        model = load_aligned_map(path, device)
        predicted = predict_learned(model, x)
        result["learned"][kind] = {"config_id": choice["config_id"], "best_validation_mse": choice["best_validation_mse"],
                                   "per_layer": layer_metrics(predicted, y)}
        del model, predicted
    shared = torch.load(out / "ridge/shared.pt", map_location=device, weights_only=True)
    source_norm = LayerNormalizer(shared["normalization"]["source"]).to(device)
    target_norm = LayerNormalizer(shared["normalization"]["target"]).to(device)
    xn = source_norm(x)
    for layer in ridge_sources:
        factor = torch.load(out / f"ridge/source_{layer:02d}.pt", map_location=device, weights_only=True)
        predicted_norm = ridge_predict_source(xn[:, layer - 1], shared["x_train"][:, layer - 1], shared["y_train"], factor)
        predicted = target_norm.inverse(predicted_norm)
        result["ridge"].append({"source_layer": layer, "selected_penalties": factor["selected_penalties"].cpu().tolist(),
                                "per_target_layer": layer_metrics(predicted, y)})
        print(f"ridge held-out evaluation: source {layer}/{ridge_sources[-1]}", flush=True)
    atomic_json(existing_path, result)
    atomic_json(marker_path, {"manifest_sha256": binding, "sha256": sha(existing_path)})
    return result


def verify_selections(out, configs, sources, binding):
    selection = read_json(out / "selected.json")
    require(selection["manifest_sha256"] == binding and selection["official_test_seen_for_selection"] is False,
            "Wrong checkpoint-selection binding")
    reproduced = {}
    for config in configs:
        directory = out / "learned" / config["id"]
        complete = read_json(directory / "complete.json")
        require(complete["complete"] and complete["manifest_sha256"] == binding
                and sha(directory / "best.pt") == complete["best_sha256"], "Incomplete/corrupt learned configuration")
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        require(best["manifest_sha256"] == binding and best["best_validation_mse"] == complete["best_validation_mse"]
                and best["architecture"] == config["architecture"], "Best checkpoint disagrees with configuration result")
        current = reproduced.get(config["kind"])
        if current is None or complete["best_validation_mse"] < current["best_validation_mse"]:
            reproduced[config["kind"]] = {"config_id": config["id"], "best_validation_mse": complete["best_validation_mse"],
                                          "best_epoch": complete["best_epoch"], "best_sha256": complete["best_sha256"]}
    require(selection["learned"] == reproduced, "Selection is not the registered validation argmin")
    marker = read_json(out / "ridge/shared.json")
    require(marker["manifest_sha256"] == binding and sha(out / "ridge/shared.pt") == marker["sha256"], "Corrupt ridge shared states")
    for layer in sources:
        marker = read_json(out / f"ridge/source_{layer:02d}.json")
        require(marker["manifest_sha256"] == binding and marker["sha256"] == sha(out / f"ridge/source_{layer:02d}.pt"),
                f"Ridge selection incomplete/corrupt: {layer}")
    return selection


def figures(out, states, validation_indices, selected, device, evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    choice = selected["matcha"]
    model = load_aligned_map(out / "learned" / choice["config_id"] / "best.pt", device)
    array = np.load(states / "gemma.npy", mmap_mode="r", allow_pickle=False)
    arch = model.map.architecture
    alpha_total = torch.zeros((arch["target_layers"], arch["source_layers"]), device=device, dtype=torch.float64)
    with torch.inference_mode():
        for start in range(0, len(validation_indices), 32):
            batch = torch.from_numpy(np.asarray(array[validation_indices[start:start + 32]], dtype=np.float32)).to(device)
            _, alpha = model(batch, return_alpha=True)
            alpha_total += alpha.double().sum(0)
    alpha = (alpha_total / len(validation_indices)).cpu().numpy()
    write_once(out / "matcha_alpha_validation.json", {"split": "LIMA validation", "matrix_target_by_source": alpha.tolist()})
    grid = np.array([[np.nan if cell["r2"] is None else cell["r2"] for cell in row["per_target_layer"]]
                     for row in evaluation["ridge"]])
    for name, matrix, xlabel, ylabel, title in [
        ("matcha_alpha.png", alpha, "Gemma source layer", "Ministral target layer", "MATCHA layer weights (LIMA validation)"),
        ("ridge_r2.png", grid, "Ministral target layer", "Gemma source layer", "Ridge held-out R² (λ selected on validation)")]:
        path = out / name
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(matrix, aspect="auto", origin="upper", interpolation="nearest",
                          extent=(0.5, matrix.shape[1] + 0.5, matrix.shape[0] + 0.5, 0.5), cmap="viridis")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        tmp = path.with_name(path.name + ".tmp")
        fig.savefig(tmp, dpi=180, format="png")
        plt.close(fig)
        os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, default=ROOT / "States/lima")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Separate 2-epoch mechanics pilot; never evaluates official test")
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--verify-only", action="store_true", help="Verify completed outputs on CPU without running maps")
    args = parser.parse_args()
    default_out = ROOT / "Maps/lima"
    require(not args.pilot or args.out is not None, "Pilot needs an explicit separate --out")
    out = (args.out or default_out).resolve()
    require(not args.pilot or out != default_out.resolve(), "Pilot cannot use full-run output")
    states = args.states.resolve()
    registration = verify_registration(ROOT)
    collection_manifest, splits = validate_collection(ROOT, states)
    design = read_json(ROOT / "Numerical/design.json")
    settings = dict(design["maps"]["learned_map_training"])
    if args.pilot:
        splits = {"train": splits["train"][:128], "validation": splits["validation"][:32], "test": []}
        settings["max_epochs"] = 2
    configs = configurations(design, args.pilot)
    sources = design["maps"]["ridge"]["source_layers_fit"][:2] if args.pilot else design["maps"]["ridge"]["source_layers_fit"]
    runtime = read_json(out / "run_manifest.json")["runtime"] if args.verify_only else None
    if not args.verify_only:
        set_seed(settings["seed"])
        require(torch.cuda.is_available() and torch.cuda.get_device_name() == design["device"], "Run map fitting/evaluation on the RTX 4000 Ada pod")
        require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Unexpected cuBLAS determinism setting")
        runtime = runtime_info(torch)
        runtime["matplotlib"] = importlib.metadata.version("matplotlib")
        require(runtime["versions"] == collection_manifest["runtime"]["versions"], "Package versions differ from collection")
        require(runtime["matplotlib"] == "3.11.2", "Matplotlib differs from the pinned requirements")
    manifest = {"schema_version": 1, "registration_commit": registration, "implementation_commit": trainer_commit(ROOT),
                "pilot": args.pilot, "runtime": runtime, "settings": settings, "configurations": configs,
                "split_indices": splits, "normalization": design["normalization"], "ridge": design["maps"]["ridge"],
                "ridge_sources": sources, "official_test_used_for_pilot": False,
                "state_sha256": {name: sha(states / name) for name in
                                 ("gemma.npy", "ministral.npy", "keys.json", "run_manifest.json", "summary.json")},
                "source_sha256": {name: sha(ROOT / name) for name in
                                  ("Numerical/design.json", "Scripts/train_maps.py", "Scripts/map_models.py", "Scripts/collect_states.py")}}
    if args.verify_only:
        require(read_json(out / "run_manifest.json") == manifest, "Training manifest differs")
        final = read_json(out / "summary.json")
        require(final["complete"] and final["manifest_sha256"] == sha(out / "run_manifest.json"), "Incomplete training summary")
        for name, digest in final["artifact_sha256"].items():
            require(sha(out / name) == digest, f"Corrupt map artifact: {name}")
        print("OK: completed maps and held-out evaluation verified; no GPU used.")
        return
    with exclusive_output(out):
        out.mkdir(parents=True, exist_ok=True)
        binding = bind_manifest(out, manifest)
        if (out / "summary.json").exists():
            final = read_json(out / "summary.json")
            require(final["manifest_sha256"] == binding, "Wrong finished run binding")
            for name, digest in final["artifact_sha256"].items():
                require(sha(out / name) == digest, f"Corrupt finished artifact: {name}")
            print("OK: finished map run verified; nothing rerun.")
            return
        device = torch.device("cuda")
        x_array = np.load(states / "gemma.npy", mmap_mode="r", allow_pickle=False)
        y_array = np.load(states / "ministral.npy", mmap_mode="r", allow_pickle=False)
        normalization_path = out / "normalization.pt"
        normalization_marker = out / "normalization.json"
        if normalization_marker.exists():
            marker = read_json(normalization_marker)
            require(marker["manifest_sha256"] == binding and sha(normalization_path) == marker["sha256"], "Corrupt normalization checkpoint")
            normal_payload = torch.load(normalization_path, map_location="cpu", weights_only=True)
            require(normal_payload["manifest_sha256"] == binding, "Normalization belongs to another run")
            normalization = normal_payload["statistics"]
        else:
            normalization = {"source": fit_statistics(x_array, splits["train"], design["normalization"]["std_floor"]),
                             "target": fit_statistics(y_array, splits["train"], design["normalization"]["std_floor"])}
            atomic_torch(normalization_path, {"manifest_sha256": binding, "fit_split": "LIMA train only", "statistics": normalization})
            atomic_json(normalization_marker, {"manifest_sha256": binding, "sha256": sha(normalization_path)})
        source_norm, target_norm = LayerNormalizer(normalization["source"]).to(device), LayerNormalizer(normalization["target"]).to(device)
        def tensor(array, indices):
            return torch.from_numpy(np.asarray(array[indices], dtype=np.float32)).to(device)
        x_train, y_train = source_norm(tensor(x_array, splits["train"])), target_norm(tensor(y_array, splits["train"]))
        x_val, y_val = source_norm(tensor(x_array, splits["validation"])), target_norm(tensor(y_array, splits["validation"]))
        selected_path = out / "selected.json"
        if args.stage in ("train", "all"):
            selected = {}
            for config in configs:
                print(f"Training/resuming {config['id']}", flush=True)
                began = time.monotonic()
                def log_epoch(item, name=config["id"]):
                    print(f"{name}: epoch {item['epoch']}/{settings['max_epochs']}, train {item['train_mse']:.6g}, validation {item['validation_mse']:.6g}, {time.monotonic()-began:.0f}s elapsed", flush=True)
                complete = train_configuration(out / "learned" / config["id"], config["kind"], config["architecture"],
                    config["learning_rate"], settings, normalization, x_train, y_train, x_val, y_val, binding, log_epoch)
                current = selected.get(config["kind"])
                if current is None or complete["best_validation_mse"] < current["best_validation_mse"]:
                    selected[config["kind"]] = {"config_id": config["id"], "best_validation_mse": complete["best_validation_mse"],
                                                "best_epoch": complete["best_epoch"], "best_sha256": complete["best_sha256"]}
            train_ridge(out, x_train, y_train, x_val, y_val, normalization, sources, design["maps"]["ridge"]["lambda_grid"], binding)
            write_once(selected_path, {"manifest_sha256": binding, "learned": selected,
                                      "selection_split": "LIMA validation only", "official_test_seen_for_selection": False})
            print("All map configurations selected on validation; official test not used for selection.", flush=True)
        if args.stage in ("evaluate", "all"):
            selected = verify_selections(out, configs, sources, binding)
            indices = splits["validation"] if args.pilot else splits["test"]
            evaluation = evaluate(out, states, indices, selected["learned"], sources, device, binding, args.pilot)
            figures(out, states, splits["validation"], selected["learned"], device, evaluation)
            artifacts = {str(p.relative_to(out)).replace('\\', '/'): sha(p) for p in out.rglob("*")
                         if p.is_file() and p.name != "summary.json" and not p.name.endswith(".tmp")}
            final = {"complete": True, "pilot": args.pilot, "manifest_sha256": binding,
                     "selected": selected["learned"], "evaluation_split": evaluation["evaluation_split"],
                     "artifact_sha256": artifacts}
            atomic_json(out / "summary.json", final)
            print(json.dumps({"selected": selected["learned"], "evaluation_split": evaluation["evaluation_split"]}, indent=2))
            print("OK: map pilot complete." if args.pilot else "OK: map training and evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
