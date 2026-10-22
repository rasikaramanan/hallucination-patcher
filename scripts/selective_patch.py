"""Copy a subset of residual channels instead of the whole 1,024-d vector.

Whole-layer patching replaces every hidden coordinate after one complete block.
This script keeps that site (last context token, one layer) but mixes only k
channels from the donor into the target residual.

Channel ranking is |donor − target| at that site. Nested top-k / bottom-k /
seeded-random subsets then show whether the answer flip is concentrated in a
few coordinates or spread across the residual. Layer 24 remains an endpoint:
it is never chosen by the peak-layer policy.
"""
import argparse
from collections import OrderedDict, defaultdict
import hashlib
import random
import numpy as np
from common import (CONDITIONS, HIDDEN_SIZE, SELECTIVE_KS, SELECTIVE_SETS, bind_manifest,
                    check_run, key, load_backend, output_dir, read_json, read_jsonl, require,
                    sha, write_json, write_jsonl)
from patch import metrics
from score import reviewed_run


def parse_ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def rank_channels(target, donor):
    delta = np.asarray(donor, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    mag = np.abs(delta)
    order = np.lexsort((np.arange(len(mag)), -mag)).tolist()
    return order, mag, delta


def stable_rng(*parts):
    digest = hashlib.sha256(repr(parts).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def choose_channels(order, k, kind, random_order):
    require(0 <= k <= HIDDEN_SIZE, "k must be in [0, hidden size].")
    if kind == "top_diff":
        return order[:k]
    if kind == "bottom_diff":
        return list(reversed(order[-k:])) if k else []
    return random_order[:k]


def peak_layers(record):
    chosen = defaultdict(list)
    baseline = {"repair": record["baseline_wrong"], "reverse": record["baseline_correct"]}
    for condition in ["repair", "reverse"]:
        sweeps = [s for s in record["sweeps"] if s["condition"] == condition and s["layer"] < 24]
        require(len(sweeps) == 23, "Need whole-layer sweeps 1–23 to pick peak layers.")
        abs_peak = max(sweeps, key=lambda s: (abs(s["delta_margin"]), -s["layer"]))
        chosen[abs_peak["layer"]].append(f"{condition}_peak_abs_delta_margin")
        def probability_shift(s, cond=condition):
            change = s["correct_probability"] - baseline[cond]["correct_probability"]
            return change if cond == "repair" else -change
        prob_peak = max(sweeps, key=lambda s: (probability_shift(s), -s["layer"]))
        chosen[prob_peak["layer"]].append(f"{condition}_peak_correct_probability")
    return {layer: sorted(set(reasons)) for layer, reasons in sorted(chosen.items())}


def mix(backend, target, donor, indices):
    if not indices:
        return target
    if len(indices) == HIDDEN_SIZE:
        return donor
    return backend.mix_residual(target, donor, indices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--limit-pairs", type=int)
    p.add_argument("--layers", help="Comma-separated layer numbers 1–23. Default: peak layers from whole-layer patching.")
    p.add_argument("--ks", default=",".join(map(str, SELECTIVE_KS)), help="Comma-separated channel counts.")
    p.add_argument("--sets", default=",".join(SELECTIVE_SETS), help="Channel sets: top_diff,bottom_diff,random.")
    p.add_argument("--conditions", default="repair,reverse,unrelated_wrong,unrelated_correct")
    p.add_argument("--scan-top", type=int, default=0, help="Also patch each of the top-N |diff| channels alone.")
    args = p.parse_args()
    require(args.limit_pairs is None or args.limit_pairs > 0, "limit-pairs must be positive.")
    ks = sorted(set(parse_ints(args.ks)))
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    require(ks and all(1 <= k <= HIDDEN_SIZE for k in ks), "Each k must be in 1..1024.")
    require(set(sets) <= set(SELECTIVE_SETS), "Unknown channel set.")
    require(set(conditions) <= set(CONDITIONS) and not any(c.startswith("noop") for c in conditions),
            "Use the causal conditions; no-ops are checked separately.")
    require(args.scan_top >= 0, "scan-top cannot be negative.")
    run = output_dir(args.run)
    rows, _ = reviewed_run(run)
    selection = read_json(run / "pair_selection.json")
    require((run / "patch_manifest.json").exists(), "Run whole-layer patch.py before selective patching.")
    backend = load_backend(args.backend, args.model)
    require(backend.n_layers == 24 and backend.hidden_size == HIDDEN_SIZE,
            "Selective-channel patching is currently restricted to the original Qwen study.")
    check_run(run, backend)
    records = {key(r): r for r in rows}
    whole = {r["pair_id"]: r for r in read_jsonl(run / "patches.jsonl")} if (run / "patches.jsonl").exists() else {}
    if args.layers:
        fixed_layers = parse_ints(args.layers)
        require(fixed_layers and all(1 <= layer <= 23 for layer in fixed_layers), "Select layers 1–23.")
        layer_policy = "fixed"
    else:
        require(set(p["pair_id"] for p in selection["pairs"]) <= set(whole),
                "Peak-layer selection needs completed whole-layer patches.jsonl, or pass --layers.")
        fixed_layers = None
        layer_policy = "peak_from_whole_layer"
    spec = {"layer_policy": layer_policy, "layers": fixed_layers, "ks": ks, "sets": sets,
            "conditions": conditions, "scan_top": args.scan_top, "hidden_size": HIDDEN_SIZE,
            "ranking": "Absolute residual difference |donor − target| at the last context token after one complete block.",
            "random_seed": 42}
    bind_manifest(run / "selective_manifest.json", {"pair_selection_sha256": sha(run / "pair_selection.json"),
                  "patch_manifest_sha256": sha(run / "patch_manifest.json"), "spec": spec})
    cache = OrderedDict()

    def baseline(k, prefix):
        cache_key = (k, tuple(prefix))
        if cache_key not in cache:
            r = records[k]
            base = backend.baseline(r["prompt_token_ids"], prefix)
            n = len(prefix)
            if r["generated_token_ids"][:n] == prefix and n < len(r["generated_token_ids"]):
                top, lp = backend.greedy(base["logits"])
                require(top == r["generated_token_ids"][n] and lp == r["generated_token_logprobs"][n],
                        "Baseline differs from this run's generation.")
            cache[cache_key] = base
        cache.move_to_end(cache_key)
        while len(cache) > 6:
            cache.popitem(last=False)
        return cache[cache_key]

    folder = run / "selective_records"
    folder.mkdir(exist_ok=True)
    for pair in selection["pairs"][:args.limit_pairs]:
        path = folder / (pair["pair_id"] + ".json")
        if path.exists():
            continue
        prefix = pair["shared_prefix_ids"]
        good, bad = pair["correct_token_id"], pair["wrong_token_id"]
        g = baseline(pair["correct_key"], prefix)
        b = baseline(pair["wrong_key"], prefix)
        u = baseline(pair["unrelated_key"], prefix)
        gm, bm = metrics(backend, g["logits"], good, bad), metrics(backend, b["logits"], good, bad)
        require(gm["top_is_correct"] and bm["top_is_wrong"], "Pair baselines do not choose their labeled branch.")
        settings = {"repair": (b, g, bm), "reverse": (g, b, gm), "unrelated_wrong": (b, u, bm),
                    "unrelated_correct": (g, u, gm)}
        if fixed_layers is not None:
            layers = {layer: ["fixed"] for layer in fixed_layers}
        else:
            layers = peak_layers(whole[pair["pair_id"]])
        rankings, sweeps, scans = [], [], []
        for layer, reasons in layers.items():
            for condition in conditions:
                target, donor, target_metrics = settings[condition]
                t_vec = backend.to_numpy(target["states"][layer - 1])
                d_vec = backend.to_numpy(donor["states"][layer - 1])
                order, mag, delta = rank_channels(t_vec, donor=d_vec)
                rankings.append({"layer": layer, "condition": condition, "layer_reasons": reasons,
                                 "mean_abs_diff": float(np.mean(mag)), "max_abs_diff": float(np.max(mag)),
                                 "top16": order[:16], "top16_abs_diff": [float(mag[i]) for i in order[:16]]})
                empty = mix(backend, target["states"][layer - 1], donor["states"][layer - 1], [])
                full = mix(backend, target["states"][layer - 1], donor["states"][layer - 1], list(range(HIDDEN_SIZE)))
                require(backend.error(backend.suffix(target, empty, layer), target["logits"]) == 0,
                        "Empty channel set changed logits.")
                full_metrics = metrics(backend, backend.suffix(target, full, layer), good, bad)
                full_delta = full_metrics["margin"] - target_metrics["margin"]
                if pair["pair_id"] in whole:
                    stored = next(s for s in whole[pair["pair_id"]]["sweeps"] if s["condition"] == condition and s["layer"] == layer)
                    require(abs(full_metrics["margin"] - stored["margin"]) < 1e-5, "k=1024 disagrees with whole-layer patch.")
                random_order = list(range(HIDDEN_SIZE))
                stable_rng(42, pair["pair_id"], layer, condition).shuffle(random_order)
                for kind in sets:
                    for k in ks:
                        indices = choose_channels(order, k, kind, random_order)
                        state = mix(backend, target["states"][layer - 1], donor["states"][layer - 1], indices)
                        m = metrics(backend, backend.suffix(target, state, layer), good, bad)
                        delta_margin = m["margin"] - target_metrics["margin"]
                        recovery = None if abs(full_delta) < 1e-8 else float(delta_margin / full_delta)
                        sweeps.append({"condition": condition, "layer": layer, "layer_reasons": reasons,
                                       "channel_set": kind, "k": k, "n_channels": len(indices),
                                       "channels": indices if k <= 64 else indices[:16],
                                       **m, "delta_margin": delta_margin, "full_delta_margin": full_delta,
                                       "recovery_fraction": recovery})
                if args.scan_top:
                    for rank, channel in enumerate(order[:args.scan_top], 1):
                        state = mix(backend, target["states"][layer - 1], donor["states"][layer - 1], [channel])
                        m = metrics(backend, backend.suffix(target, state, layer), good, bad)
                        scans.append({"condition": condition, "layer": layer, "rank": rank, "channel": channel,
                                      "abs_diff": float(mag[channel]), "signed_diff": float(delta[channel]),
                                      **m, "delta_margin": m["margin"] - target_metrics["margin"]})
        for base in [g, b, u]:
            require(backend.error(backend.unchanged_logits(base), base["logits"]) == 0, "Intervention mutated target prefix cache.")
        write_json(path, {**pair, "shared_prefix_text": backend.tokenizer.decode(prefix),
                   "correct_token_text": backend.tokenizer.decode([good]), "wrong_token_text": backend.tokenizer.decode([bad]),
                   "baseline_correct": gm, "baseline_wrong": bm, "layer_reasons": layers,
                   "validation": {"empty_mix_unchanged": True, "full_mix_matches_whole_layer": pair["pair_id"] in whole,
                                  "cache_immutable": True},
                   "rankings": rankings, "sweeps": sweeps, "single_channel": scans})
        backend.clear()
        print(f"Selectively patched {pair['pair_id']} · layers {sorted(layers)}", flush=True)
    completed = [read_json(folder / (p["pair_id"] + ".json")) for p in selection["pairs"] if (folder / (p["pair_id"] + ".json")).exists()]
    write_jsonl(run / "selective_patches.jsonl", completed)
    print(f"Saved {len(completed)}/{len(selection['pairs'])} selective pairs.")


if __name__ == "__main__":
    main()
