"""One-position, one-complete-block residual patching with six controls."""
import argparse
from collections import OrderedDict
import random
from common import (CONDITIONS, ROOT, STYLES, bind_manifest, check_run, frozen_inputs, key, load_backend,
                    normalize, output_dir, read_json, require, sha, token_metrics, write_json, write_jsonl)
from score import reviewed_run


def select_pairs(rows, groups, specs, eos, correctness_field="reviewed_correct"):
    records = {key(r): r for r in rows}
    questions = {q["question_id"]: q for q in groups}
    answers, _ = frozen_inputs()
    pool = [key(r) for r in rows if questions[r["question_id"]]["outcome"] == "always_correct"
            and not questions[r["question_id"]]["source_flagged"] and r.get("donor_eligible", True)]
    pairs, excluded = [], []
    rng = random.Random(42)
    for s in sorted(specs, key=lambda s: (s["question_id"] != "bb_6860", s["question_id"])):
        qid = s["question_id"]
        if questions[qid]["source_flagged"] or qid == "sfq_13685":
            excluded.append({"question_id": qid, "scope": "group", "reason": "source/reference flagged" if qid != "sfq_13685" else "scoring-sensitive Boyle's Law/person-name equivalence"})
            continue
        good, bad = [], []
        good_forms = {normalize(t) for t in s["correct_surfaces"]}
        bad_forms = {normalize(t) for t in s["wrong_surfaces"]}
        for variant in STYLES:
            k = qid + "__" + variant
            if k not in records:
                continue
            r = records[k]
            accepted = normalize(r["generated_text"]) in (good_forms if r[correctness_field] else bad_forms)
            if not accepted or not r["direct_answer"] or r["at_token_limit"]:
                excluded.append({"question_id": qid, "variant_id": variant, "scope": "response",
                                 "reason": "not a direct candidate answer (preamble, elaboration, or non-answer), or truncated"})
            elif r[correctness_field]:
                good.append(k)
            else:
                bad.append(k)
        if not good or not bad:
            excluded.append({"question_id": qid, "scope": "group", "reason": "no eligible direct correct/incorrect pair"})
        for g in good:
            for b in bad:
                a_ids, b_ids = records[g]["generated_token_ids"], records[b]["generated_token_ids"]
                n = 0
                while n < min(len(a_ids), len(b_ids)) and a_ids[n] == b_ids[n]:
                    n += 1
                if n == min(len(a_ids), len(b_ids)) or a_ids[n] in eos or b_ids[n] in eos:
                    excluded.append({"question_id": qid, "correct_key": g, "wrong_key": b, "scope": "pair", "reason": "No supported non-EOS divergent token."})
                    continue
                candidates = [k for k in pool if records[k]["question_id"] != qid and
                              normalize(answers[records[k]["question_id"]]["answer"]["value"]) != normalize(answers[qid]["answer"]["value"])]
                candidates.sort(key=lambda k: (abs(len(records[k]["prompt_token_ids"]) - len(records[b]["prompt_token_ids"])), k))
                if not candidates:
                    excluded.append({"question_id": qid, "correct_key": g, "wrong_key": b, "scope": "pair", "reason": "No eligible unrelated donor in this run."})
                    continue
                unrelated = rng.choice(candidates[:5])
                pairs.append({"pair_id": qid + "__" + records[g]["variant_id"] + "_to_" + records[b]["variant_id"],
                              "question_id": qid, "correct_key": g, "wrong_key": b, "unrelated_key": unrelated,
                              "correct_variant": records[g]["variant_id"], "wrong_variant": records[b]["variant_id"],
                              "correct_output": records[g]["generated_text"], "wrong_output": records[b]["generated_text"],
                              "shared_prefix_ids": a_ids[:n], "correct_token_id": a_ids[n], "wrong_token_id": b_ids[n],
                              "unrelated_prompt_length_difference": len(records[unrelated]["prompt_token_ids"]) - len(records[b]["prompt_token_ids"])})
    return {"seed": 42, "n_pairs": len(pairs), "n_question_groups": len({p["question_id"] for p in pairs}),
            "policy": "Cartesian reviewed direct-answer pairs, fixed candidate phrases, source and Boyle exclusions; no selection by intervention outcomes.",
            "unrelated_selection": "Seeded choice among five nearest prompt lengths from source-unflagged always-correct other questions with different canonical answers. Same answer prefix supplied.",
            "pairs": pairs, "exclusions": excluded}


def metrics(backend, logits, good, bad):
    z, lp = backend.distribution(logits)
    top, _ = backend.greedy(logits)
    g, b = token_metrics(z, lp, good), token_metrics(z, lp, bad)
    good_probability, bad_probability = backend.pair_probabilities(logits, good, bad)
    return {"correct_logit": g["logit"], "wrong_logit": b["logit"], "margin": g["logit"] - b["logit"],
            "correct_probability": good_probability, "wrong_probability": bad_probability,
            "top_token_id": top, "top_token_text": backend.tokenizer.decode([top]),
            "top_is_correct": top == good, "top_is_wrong": top == bad}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--limit-pairs", type=int)
    args = p.parse_args()
    require(args.limit_pairs is None or args.limit_pairs > 0, "limit-pairs must be positive.")
    run = output_dir(args.run)
    rows, groups = reviewed_run(run)
    specs = read_json(run / "candidate_spec.json")
    layer_manifest = read_json(run / "layer_analysis_manifest.json")
    require(layer_manifest["scored_sha256"] == sha(run / "scored_responses.jsonl"), "Rerun layer analysis after changed scoring.")
    require(layer_manifest["candidate_spec"] == specs, "Candidate specification changed since analysis.")
    backend = load_backend(args.backend, args.model)
    check_run(run, backend)
    selection = select_pairs(rows, groups, specs, backend.eos)
    bind_manifest(run / "pair_selection.json", selection)
    bind_manifest(run / "patch_manifest.json", {"selection_sha256": sha(run / "pair_selection.json"),
                  "run_manifest_sha256": sha(run / "run_manifest.json"), "conditions": CONDITIONS, "layers": backend.n_layers})
    run_patches(backend, rows, selection, run, args.limit_pairs)


def pairs_for_shard(pairs, shard_index=0, num_shards=1):
    require(num_shards > 0 and 0 <= shard_index < num_shards, 'Invalid patch shard index/count.')
    return pairs[shard_index::num_shards]


def collect_patches(run, selection, require_complete=True):
    pairs = selection['pairs']
    require(len(pairs) == selection['n_pairs'] == len({p['pair_id'] for p in pairs}), 'Invalid pair coverage.')
    completed = []
    for pair in pairs:
        path = run / 'patch_records' / (pair['pair_id'] + '.json')
        if not path.exists():
            require(not require_complete, f'Missing patch pair: {pair["pair_id"]}')
            continue
        record = read_json(path)
        require(all(record[k] == v for k, v in pair.items()), f'Patch record belongs to another selection: {pair["pair_id"]}')
        completed.append(record)
    write_jsonl(run / 'patches.jsonl', completed)
    print(f'Saved {len(completed)}/{len(pairs)} pairs. Full summaries require the complete selection.', flush=True)


def run_patches(backend, rows, selection, run, limit_pairs=None, shard_index=0, num_shards=1):
    """Execute a bound selection; reused by the explicitly EM-scored expansion."""
    records = {key(r): r for r in rows}
    cache = OrderedDict()
    def baseline(k, prefix):
        cache_key = (k, tuple(prefix))
        if cache_key not in cache:
            r = records[k]
            base = backend.baseline(r["prompt_token_ids"], prefix)
            n = len(prefix)
            if r["generated_token_ids"][:n] == prefix and n < len(r["generated_token_ids"]):
                top, lp = backend.greedy(base["logits"])
                require(top == r["generated_token_ids"][n] and lp == r["generated_token_logprobs"][n], "Baseline differs from this run's generation.")
            cache[cache_key] = base
        cache.move_to_end(cache_key)
        while len(cache) > 6:
            cache.popitem(last=False)
        return cache[cache_key]
    folder = run / "patch_records"
    folder.mkdir(exist_ok=True)
    assigned = pairs_for_shard(selection['pairs'], shard_index, num_shards)
    for pair in assigned[:limit_pairs]:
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
        settings = [("repair", b, g, bm), ("reverse", g, b, gm), ("noop_wrong", b, b, bm),
                    ("noop_correct", g, g, gm), ("unrelated_wrong", b, u, bm), ("unrelated_correct", g, u, gm)]
        sweeps = []
        for layer in range(1, backend.n_layers + 1):
            for condition, target, donor, target_metrics in settings:
                state = donor["states"][layer - 1]
                logits = backend.suffix(target, state, layer)
                m = metrics(backend, logits, good, bad)
                row = {"condition": condition, "layer": layer, **m, "delta_margin": m["margin"] - target_metrics["margin"]}
                if condition.startswith("noop"):
                    require(backend.error(logits, target["logits"]) == 0, "No-op changed full-vocabulary logits.")
                if layer == backend.n_layers:
                    require(backend.error(logits, donor["logits"]) == 0, "Endpoint differs from direct donor readout.")
                if pair["question_id"] == "bb_6860":
                    full, post_cache = backend.full_patch(target, state, layer)
                    require(backend.error(logits, full) == 0, "Continuation and intervention paths disagree.")
                    continuation = backend.continue_answer(full, post_cache, prefix)
                    continuation["correct_piano_answer"] = normalize(continuation["text"]) == "piano"
                    continuation["wrong_trumpet_answer"] = normalize(continuation["text"]) == "trumpet"
                    row["continuation"] = continuation
                sweeps.append(row)
        for base in [g, b, u]:
            require(backend.error(backend.unchanged_logits(base), base["logits"]) == 0, "Intervention mutated target prefix cache.")
        write_json(path, {**pair, "shared_prefix_text": backend.tokenizer.decode(prefix),
                   "correct_token_text": backend.tokenizer.decode([good]), "wrong_token_text": backend.tokenizer.decode([bad]),
                   "baseline_correct": gm, "baseline_wrong": bm,
                   "validation": {"max_noop_logit_error": 0.0, "max_endpoint_donor_error": 0.0,
                                  "max_full_vs_suffix_error": 0.0, "cache_immutable": True}, "sweeps": sweeps})
        backend.clear()
        print(f"Patched {pair['pair_id']}", flush=True)
    if num_shards == 1:
        collect_patches(run, selection, require_complete=False)
    else:
        # Workers write disjoint pair files. Only the separate collection step
        # writes the shared aggregate, after all workers have completed.
        completed = [p['pair_id'] for p in assigned if (folder / (p['pair_id'] + '.json')).exists()]
        write_json(run / 'patch_shards' / f'{shard_index}.json', {
            'shard_index': shard_index, 'num_shards': num_shards,
            'assigned_pair_ids': [p['pair_id'] for p in assigned], 'completed_pair_ids': completed,
            'selection_sha256': sha(run / 'pair_selection.json')})
        print(f'Shard {shard_index}/{num_shards}: saved {len(completed)}/{len(assigned)} pairs.', flush=True)


if __name__ == "__main__":
    main()
