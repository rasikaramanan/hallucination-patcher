"""Lens-rise layer for the fixed lens-rise arm, from the correct/wrong patching pairs.

For every pair of the chosen half (Numerical/pair_selection.json, filtered by split.json):
  context  = prompt tokens + shared_prefix_ids, run exactly like generation
             (prefill prompt[:-1], then single-token steps), once for the pair's correct
             wording and once for its wrong wording
  check    = at that position the greedy token must be correct_token_id (correct run) and
             wrong_token_id (wrong run) on this GPU; pairs that do not reproduce are dropped
  margin_L = logit(correct_token_id) - logit(wrong_token_id), logit lens at layer L = 1..26
             (final norm + tied output head; layer 26 equals the model's logits)
  gap d_L  = margin_L(correct run) - margin_L(wrong run)
  rise_L   = d_L - d_(L-1)
Average rise within each question, then across questions (equal weight). L* = argmax over
L = 2..25 (the endpoint 26 is excluded, as in the patching tables), and the arm's layer is
M = L* - 1. The literal variant (rise of the correct run's margin alone) is reported as a check.

Usage (on the GPU pod):
  python Scripts/lens_rise.py --set tuning         # the layer choice
  python Scripts/lens_rise.py --set test           # only for later per-question analysis

Output (default Runs/lens_rise/<set>/): pairs.jsonl, per_question.json, summary.json.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arms.greedy import greedy_choice  # noqa: E402
from config import MODEL_ID, REVISION, parse_config  # noqa: E402
from generate import STYLES, load_inputs, sha256, write_json  # noqa: E402
from load_model import (check_settings_file, installed_versions, load_from_config, prefill,  # noqa: E402
                        prompt_ids, readout, require, step)


def prompt_text(questions, paraphrases, k):
    qid, variant = k.split("__")
    require(variant in STYLES, f"Unknown wording in key {k}")
    return questions[qid]["question"] if variant == "original" else paraphrases[(qid, variant)]


@torch.inference_mode()
def layer_logits(lm, prompt, prefix):
    """All 26 logit-lens rows [26, V] (BF16) at the position that predicts the first divergent token,
    built like generation: prefill prompt[:-1], then one cached step per remaining token."""
    cache = prefill(lm, prompt[:-1])
    tokens = [prompt[-1], *prefix]
    for t in tokens[:-1]:
        _, cache, _ = step(lm, t, cache)
    logits, _, states = step(lm, tokens[-1], cache, capture=True)
    rows = torch.cat([readout(lm, s)[0] for s in states], dim=0)  # [26, V]
    require(bool((rows[-1] == logits[0, -1]).all()), "Layer-26 readout differs from the model logits.")
    return rows, greedy_choice(logits)[0]


def mean(values):
    return sum(values) / len(values)


def analyse(pairs, n_layers, first=2, last=None):
    """Per-question and aggregate rises from pair margins. Returns (per_question, summary_part)."""
    last = last or n_layers - 1
    steps = list(range(first, last + 1))
    by_q = defaultdict(list)
    for p in pairs:
        if p["reproduced"]:
            by_q[p["question_id"]].append(p)
    per_question = {}
    for qid, ps in sorted(by_q.items()):
        gap = [[c - w for c, w in zip(p["margin_correct_run"], p["margin_wrong_run"])] for p in ps]
        gap_rise = {L: mean([g[L - 1] - g[L - 2] for g in gap]) for L in steps}
        lit_rise = {L: mean([p["margin_correct_run"][L - 1] - p["margin_correct_run"][L - 2] for p in ps]) for L in steps}
        per_question[qid] = {"n_pairs": len(ps), "gap_rise": gap_rise, "literal_rise": lit_rise,
                             "peak_layer": max(steps, key=lambda L: (gap_rise[L], L)),
                             "literal_peak_layer": max(steps, key=lambda L: (lit_rise[L], L))}
    if not per_question:
        return per_question, {"chosen_layer": None, "reason": "no reproduced pairs"}
    agg = {L: mean([q["gap_rise"][L] for q in per_question.values()]) for L in steps}
    lit = {L: mean([q["literal_rise"][L] for q in per_question.values()]) for L in steps}
    top = sorted(steps, key=lambda L: (agg[L], L), reverse=True)        # ties -> higher layer
    top_lit = sorted(steps, key=lambda L: (lit[L], L), reverse=True)
    return per_question, {
        "steps_ranked": [{"step": f"{L - 1}->{L}", "mean_gap_rise": agg[L]} for L in top[:5]],
        "peak_step": f"{top[0] - 1}->{top[0]}", "chosen_layer": top[0] - 1,
        "literal_peak_step": f"{top_lit[0] - 1}->{top_lit[0]}", "literal_chosen_layer": top_lit[0] - 1,
        "mean_gap_rise_by_layer": {str(L): agg[L] for L in steps},
        "mean_literal_rise_by_layer": {str(L): lit[L] for L in steps},
        "n_questions_used": len(per_question)}


def main():
    config = parse_config(["paths", "model", "lens"], description=__doc__)
    require(config.question_set in ("tuning", "test"), "Give --set tuning (layer choice) or --set test (analysis).")
    check_settings_file(config.settings_file)
    questions, paraphrases = load_inputs(config.data)
    split = json.loads(config.split_file.read_text(encoding="utf-8"))
    keep = set(split[config.question_set])
    selection = json.loads((config.numerical / "pair_selection.json").read_text(encoding="utf-8"))
    pairs = [p for p in selection["pairs"] if p["question_id"] in keep][:config.limit]
    out = config.out or config.runs / "lens_rise" / config.question_set
    out.mkdir(parents=True, exist_ok=True)

    lm = load_from_config(config)
    # Group the work by context so each (wording, prefix) is run once.
    contexts = defaultdict(set)
    for p in pairs:
        for k in (p["correct_key"], p["wrong_key"]):
            contexts[(k, tuple(p["shared_prefix_ids"]))].add((p["correct_token_id"], p["wrong_token_id"]))
    print(f"{len(pairs)} {config.question_set} pairs from {len(keep)} questions -> {len(contexts)} contexts -> {out}", flush=True)
    margins, tops, start = {}, {}, time.monotonic()
    for i, ((k, prefix), token_pairs) in enumerate(sorted(contexts.items()), 1):
        rows, top = layer_logits(lm, prompt_ids(lm, prompt_text(questions, paraphrases, k)), list(prefix))
        tops[(k, prefix)] = top
        for c, w in token_pairs:
            margins[(k, prefix, c, w)] = (rows[:, c].float() - rows[:, w].float()).tolist()
        del rows
        if i % 100 == 0 or i == len(contexts):
            print(f"{i}/{len(contexts)} contexts, {time.monotonic() - start:.0f}s", flush=True)

    records = []
    for p in pairs:
        prefix, c, w = tuple(p["shared_prefix_ids"]), p["correct_token_id"], p["wrong_token_id"]
        top_c, top_w = tops[(p["correct_key"], prefix)], tops[(p["wrong_key"], prefix)]
        records.append({"pair_id": p["pair_id"], "question_id": p["question_id"],
                        "correct_key": p["correct_key"], "wrong_key": p["wrong_key"],
                        "shared_prefix_len": len(prefix), "correct_token_id": c, "wrong_token_id": w,
                        "top_token_correct_run": top_c, "top_token_wrong_run": top_w,
                        "reproduced": top_c == c and top_w == w,
                        "margin_correct_run": margins[(p["correct_key"], prefix, c, w)],
                        "margin_wrong_run": margins[(p["wrong_key"], prefix, c, w)]})
    per_question, result = analyse(records, lm.n_layers)
    dropped = [r["pair_id"] for r in records if not r["reproduced"]]
    summary = {"set": config.question_set, "model_id": MODEL_ID, "revision": REVISION,
               "device": torch.cuda.get_device_name() if lm.device.type == "cuda" else str(lm.device),
               "versions": installed_versions(),
               "inputs_sha256": {f.name: sha256(f) for f in (config.split_file, config.numerical / "pair_selection.json")},
               "n_pairs": len(records), "n_reproduced": len(records) - len(dropped), "n_dropped": len(dropped),
               "dropped_pair_ids": dropped, "n_questions_in_set": len(keep), **result,
               "rule": "gap rise, mean within question then across questions; L* over 2..25; M = L* - 1"}
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    write_json(out / "per_question.json", per_question)
    write_json(out / "summary.json", summary)
    print(f"reproduced {summary['n_reproduced']}/{summary['n_pairs']} pairs "
          f"({summary.get('n_questions_used', 0)} questions); peak {summary.get('peak_step')} -> layer {summary['chosen_layer']}; "
          f"literal check: {summary.get('literal_peak_step')} -> layer {summary.get('literal_chosen_layer')}")
    for row in summary.get("steps_ranked", []):
        print(f"  {row['step']}: {row['mean_gap_rise']:+.3f}")


if __name__ == "__main__":
    main()
