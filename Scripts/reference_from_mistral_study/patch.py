"""Activation patching on the correct/wrong pairs (Numerical/pair_selection.json), one layer per trial.

For each pair there are three contexts, each = prompt tokens + shared_prefix_ids, run like
generation (prefill prompt[:-1], then one cached step per remaining token; the step on the last context
token predicts the first divergent token):
  C  the correct wording        W  the wrong wording        U  the unrelated donor prompt
Conditions (target <- donor):
  repair             W <- C          reverse            C <- W
  noop_wrong         W <- W          noop_correct       C <- C
  unrelated_wrong    W <- U          unrelated_correct  C <- U
Trial (condition, L), for L = 1..26: run the target's last context token on a deep copy of the
target's cache, with a forward hook on decoder block L that replaces the block's output at that
position by the donor's block-L output at the donor's last context token. One layer per trial;
patches never accumulate; earlier positions keep the target's own cache; weights never change.

Recorded per trial: margin = logit(c) - logit(w) in float32 (c, w = the pair's divergent tokens),
the global top token (greedy rule), and a hit: top == c for repair / unrelated_wrong, top == w for
reverse / unrelated_correct, top == the target's own token for the no-op conditions.

Required checks (a failure stops the run, except reproduction, which drops the pair with a reason):
  reproduction  unpatched top token is c in C and w in W on this GPU
  no-op         noop logits equal the unpatched target logits exactly, full vocabulary, every L
  endpoint      patching at L = 26 reproduces the donor's own logits exactly, full vocabulary
  cache         the target caches are bit-identical after all trials (and a fresh unpatched step
                still gives the baseline logits)

Usage (pod):
  python -I Scripts/patch.py --limit 10 --out Runs/patching/pilot10     # pilot, timed
  python -I Scripts/patch.py                                            # all pairs, resumable
Output (default Runs/patching/all/): run_manifest.json, records/<pair_id>.json (one per pair,
written atomically), pairs.jsonl and summary.json at the end. Rerun the same command to resume.
Analysis is in patch_analysis.py (standard library, laptop).
"""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arms.greedy import greedy_choice  # noqa: E402
from config import MODEL_ID, REVISION, parse_config  # noqa: E402
from generate import CODE_FILES, bind_manifest, load_inputs, sha256, write_json  # noqa: E402
from lens_rise import prompt_text  # noqa: E402
from load_model import (check_settings_file, installed_versions, load_from_config, prefill,  # noqa: E402
                        prompt_ids, require, step)

CONDITIONS = {  # name: (target context, donor context, token that counts as a hit)
    "repair": ("W", "C", "c"), "reverse": ("C", "W", "w"),
    "noop_wrong": ("W", "W", "w"), "noop_correct": ("C", "C", "c"),
    "unrelated_wrong": ("W", "U", "c"), "unrelated_correct": ("C", "U", "w"),
}
PATCH_CODE_FILES = CODE_FILES + ["patch.py", "lens_rise.py"]


def cache_tensors(cache):
    """Every key/value tensor in a transformers cache, in a fixed order."""
    if hasattr(cache, "layers"):
        out = []
        for layer in cache.layers:
            out += [t for t in (getattr(layer, "keys", None), getattr(layer, "values", None)) if torch.is_tensor(t)]
        if out:
            return out
    if hasattr(cache, "to_legacy_cache"):
        return [t for kv in cache.to_legacy_cache() for t in kv]
    raise RuntimeError(f"Cannot read tensors from cache type {type(cache).__name__}.")


def same_cache(a, b):
    ta, tb = cache_tensors(a), cache_tensors(b)
    return len(ta) == len(tb) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(ta, tb))


@torch.inference_mode()
def context(lm, prompt, prefix):
    """Built exactly like generation (and lens_rise.py): prefill prompt[:-1], then one cached step per
    remaining token (the last prompt token and the shared prefix). Returns the cache over all context
    tokens but the last, the last token, and the unpatched output there: logits [1, 1, V] and the
    26 block outputs (each [1, 1, H])."""
    cache = prefill(lm, prompt[:-1])
    tokens = [prompt[-1], *prefix]
    for t in tokens[:-1]:
        _, cache, _ = step(lm, t, cache)
    logits, _, states = step(lm, tokens[-1], copy.deepcopy(cache), capture=True)
    return {"cache": cache, "last": tokens[-1], "logits": logits, "states": states,
            "n_tokens": len(prompt) + len(prefix)}


@torch.inference_mode()
def patched_step(lm, ctx, layer, vector):
    """One step of the target's last context token with block `layer` (1-based) output replaced."""
    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        require(hidden.shape == vector.shape and hidden.dtype == vector.dtype, "Patch vector shape/dtype mismatch.")
        new = vector.clone()
        return (new, *output[1:]) if isinstance(output, tuple) else new

    handle = lm.layers[layer - 1].register_forward_hook(hook)
    try:
        logits, _, _ = step(lm, ctx["last"], copy.deepcopy(ctx["cache"]))
    finally:
        handle.remove()
    return logits


@torch.inference_mode()
def run_pair(lm, pair, prompts):
    c, w = pair["correct_token_id"], pair["wrong_token_id"]
    prefix = pair["shared_prefix_ids"]
    ctx = {name: context(lm, prompts[k], prefix) for name, k in
           (("C", pair["correct_key"]), ("W", pair["wrong_key"]), ("U", pair["unrelated_key"]))}
    top = {name: greedy_choice(x["logits"])[0] for name, x in ctx.items()}
    base = {"pair_id": pair["pair_id"], "question_id": pair["question_id"], "correct_token_id": c, "wrong_token_id": w,
            "shared_prefix_len": len(prefix), "top_token_correct_run": top["C"], "top_token_wrong_run": top["W"],
            "top_token_unrelated_run": top["U"],
            "baseline_margin": {n: float(x["logits"][0, -1, c].float() - x["logits"][0, -1, w].float()) for n, x in ctx.items()}}
    if top["C"] != c or top["W"] != w:
        return {**base, "reproduced": False,
                "drop_reason": f"unpatched top tokens {top['C']}/{top['W']} differ from c/w {c}/{w} on this GPU"}
    snapshot = {n: copy.deepcopy(ctx[n]["cache"]) for n in ("C", "W")}
    n_layers = lm.n_layers
    tokens = {"c": c, "w": w}
    result = {}
    for cond, (target, donor, hit_token) in CONDITIONS.items():
        margins, tops, hits = [], [], []
        for L in range(1, n_layers + 1):
            logits = patched_step(lm, ctx[target], L, ctx[donor]["states"][L - 1])
            row = logits[0, -1]
            margins.append(float(row[c].float() - row[w].float()))
            t = greedy_choice(logits)[0]
            tops.append(t)
            hits.append(t == tokens[hit_token])
            if donor == target:
                require(torch.equal(logits, ctx[target]["logits"]), f"No-op patch changed the logits ({cond}, L{L}).")
            if L == n_layers:
                require(torch.equal(logits, ctx[donor]["logits"]),
                        f"Endpoint patch does not reproduce the donor logits ({cond}, {pair['pair_id']}).")
        result[cond] = {"margin": margins, "top_token": tops, "hit": hits}
    for n in ("C", "W"):
        require(same_cache(ctx[n]["cache"], snapshot[n]), f"Cache of {n} was mutated ({pair['pair_id']}).")
        again, _, _ = step(lm, ctx[n]["last"], copy.deepcopy(ctx[n]["cache"]))
        require(torch.equal(again, ctx[n]["logits"]), f"Fresh step differs from baseline ({n}, {pair['pair_id']}).")
    return {**base, "reproduced": True, "conditions": result}


def main():
    config = parse_config(["paths", "model", "patch"], description=__doc__)
    check_settings_file(config.settings_file)
    questions, paraphrases = load_inputs(config.data)
    selection_path = config.numerical / "pair_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    pairs = sorted(selection["pairs"], key=lambda p: p["pair_id"])
    require(len(pairs) == selection["n_pairs"], "pair_selection.json is inconsistent.")
    if config.limit:
        require(config.out is not None, "--limit needs its own --out (never write a partial run into the main folder).")
        pairs = pairs[:config.limit]
    out = Path(config.out or config.runs / "patching" / "all")
    (out / "records").mkdir(parents=True, exist_ok=True)

    lm = load_from_config(config)
    keys = sorted({p[k] for p in pairs for k in ("correct_key", "wrong_key", "unrelated_key")})
    prompts = {k: prompt_ids(lm, prompt_text(questions, paraphrases, k)) for k in keys}
    manifest = {"model_id": MODEL_ID, "revision": REVISION, "conditions": CONDITIONS, "n_layers": lm.n_layers,
                "n_pairs": len(pairs), "pair_ids_sha256": hashlib.sha256("\n".join(p["pair_id"] for p in pairs).encode()).hexdigest(),
                "stop_ids": sorted(lm.stop_ids), "versions": installed_versions(),
                "device": torch.cuda.get_device_name() if lm.device.type == "cuda" else str(lm.device),
                "inputs_sha256": {f.name: sha256(f) for f in (selection_path, config.data / "questions_2000.jsonl",
                                                               config.data / "paraphrases_10000.jsonl")},
                "code_sha256": {name: sha256(Path(__file__).parent / name) for name in PATCH_CODE_FILES}}
    bind_manifest(out, manifest)
    print(f"{len(pairs)} pairs x {len(CONDITIONS)} conditions x {lm.n_layers} layers -> {out}", flush=True)

    records, new, start = [], 0, time.monotonic()
    for i, pair in enumerate(pairs, 1):
        path = out / "records" / f"{pair['pair_id']}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            require(rec["pair_id"] == pair["pair_id"], f"{path.name} belongs to another pair.")
        else:
            began = time.monotonic()
            rec = {**run_pair(lm, pair, prompts), "seconds": time.monotonic() - began}
            write_json(path, rec)
            new += 1
        records.append(rec)
        if i % 10 == 0 or i == len(pairs):
            el = time.monotonic() - start
            eta = el / max(new, 1) * (len(pairs) - i) if new else 0
            print(f"{i}/{len(pairs)} pairs ({new} new) {el:.0f}s elapsed, ~{eta / 60:.0f} min left", flush=True)

    kept = [r for r in records if r["reproduced"]]
    nonterminal = range(lm.n_layers - 1)
    summary = {"model_id": MODEL_ID, "revision": REVISION, "device": manifest["device"], "n_pairs": len(records),
               "n_reproduced": len(kept), "n_questions_reproduced": len({r["question_id"] for r in kept}),
               "dropped": [{"pair_id": r["pair_id"], "reason": r["drop_reason"]} for r in records if not r["reproduced"]],
               "checks": "no-op exact, endpoint exact, cache unchanged: passed for every reproduced pair",
               "raw_hit_rate_nonterminal_layers": {cond: (sum(r["conditions"][cond]["hit"][i] for r in kept for i in nonterminal)
                                                          / (len(kept) * len(nonterminal))) if kept else None
                                                   for cond in CONDITIONS},
               "mean_seconds_per_pair": sum(r["seconds"] for r in records) / len(records) if records else None,
               "note": "Question-balanced hit rates and adjacent jumps: patch_analysis.py."}
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    write_json(out / "summary.json", summary)
    print(f"reproduced {len(kept)}/{len(records)} pairs; checks passed; "
          f"mean {summary['mean_seconds_per_pair']:.1f}s per pair")
    for cond, v in summary["raw_hit_rate_nonterminal_layers"].items():
        print(f"  hit rate L1-{lm.n_layers - 1} {cond:18} {v:.3f}" if v is not None else f"  {cond}: n/a")


if __name__ == "__main__":
    main()
