"""Compare fixed candidate tokens under each prompt and shared-prefix context."""
import argparse
from collections import defaultdict
import numpy as np
from common import (ROOT, bind_manifest, check_run, frozen_inputs, key, load_backend, normalize,
                    output_dir, read_json, require, sha, token_metrics, write_json, write_jsonl)
from score import reviewed_run


def candidate_specs(rows, groups, backend, correctness_field="reviewed_correct", include_reference=True):
    original = ({s["question_id"]: s for s in read_json(ROOT / "reference/candidate_spec.json")}
                if include_reference else {})
    by_q = defaultdict(list)
    for row in rows:
        by_q[row["question_id"]].append(row)
    specs, exclusions = [], []
    for group in groups:
        if group["outcome"] != "mixed":
            continue
        qid = group["question_id"]
        source = original.get(qid, {})
        candidates = []
        for role in ["correct", "wrong"]:
            for surface in source.get(role + "_surfaces", []):
                ids = backend.tokenizer.encode(surface, add_special_tokens=False)
                candidates.append({"role": role, "surface": surface, "answer_token_ids": ids})
        for r in by_q[qid]:
            role = "correct" if r[correctness_field] else "wrong"
            surface = r.get("candidate_surface")
            if surface:
                require(isinstance(surface, str), "candidate_surface must be a string or null.")
                ids = backend.tokenizer.encode(surface, add_special_tokens=False)
            elif r["direct_answer"] and not r["at_token_limit"]:
                ids = []
                for i in r["generated_token_ids"]:
                    if i in backend.eos:
                        break
                    ids.append(i)
                surface = backend.tokenizer.decode(ids)
            else:
                continue
            if ids and not any(c["role"] == role and c["answer_token_ids"] == ids for c in candidates):
                candidates.append({"role": role, "surface": surface, "answer_token_ids": ids})
        if not all(any(c["role"] == role for c in candidates) for role in ["correct", "wrong"]):
            exclusions.append({"question_id": qid, "reason": "Need explicitly annotated correct and wrong candidate phrases."})
            continue
        # Candidate phrases stay constant across variants and layers.
        for role in ["correct", "wrong"]:
            for i, c in enumerate(c for c in candidates if c["role"] == role):
                c["candidate_id"] = f"{role}_{i}"
        specs.append({"question_id": qid,
                      "correct_surfaces": [c["surface"] for c in candidates if c["role"] == "correct"],
                      "wrong_surfaces": [c["surface"] for c in candidates if c["role"] == "wrong"],
                      "notes": source.get("notes", "Observed direct answers or explicitly annotated phrases."),
                      "candidates": candidates})
    return specs, exclusions


def curves(backend, states, candidates, offset=0):
    result = [{**c, "token_id": c["answer_token_ids"][offset],
               "token_text": backend.tokenizer.decode([c["answer_token_ids"][offset]]), "layers": []} for c in candidates]
    for layer, state in enumerate(states, 1):
        z, lp = backend.distribution(backend.readout(state))
        require(np.isfinite(z).all() and np.isfinite(lp).all(), "Nonfinite candidate readout.")
        for c in result:
            c["layers"].append({"layer": layer, **token_metrics(z, lp, c["token_id"])})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    run = output_dir(args.run)
    frozen_inputs()
    rows, groups = reviewed_run(run)
    backend = load_backend(args.backend, args.model)
    check_run(run, backend)
    specs, excluded = candidate_specs(rows, groups, backend)
    bind_manifest(run / "layer_analysis_manifest.json", {"responses_sha256": sha(run / "responses.jsonl"),
                  "scored_sha256": sha(run / "scored_responses.jsonl"), "candidate_spec": specs})
    all_rows = []
    for spec in specs:
        candidates = spec["candidates"]
        good = next(c for c in candidates if c["role"] == "correct")
        conditional = []
        for wrong in [c for c in candidates if c["role"] == "wrong"]:
            a, b = good["answer_token_ids"], wrong["answer_token_ids"]
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            if n == min(len(a), len(b)):
                excluded.append({"question_id": spec["question_id"], "candidate_id": wrong["candidate_id"],
                                 "reason": "Prefix-contained/equal candidates need an EOS-aware method; no divergent-token comparison."})
            elif n:
                conditional.append((good, wrong, n))
        for r in [r for r in rows if r["question_id"] == spec["question_id"]]:
            with np.load(run / "activations" / (key(r) + ".npz")) as saved:
                require(saved["prompt_token_ids"].tolist() == r["prompt_token_ids"], "Activation context mismatch.")
                require(saved["residuals"].shape == (backend.n_layers, backend.hidden_size), "Unexpected last-position residual dimensions.")
                states = [backend.from_numpy(s) for s in saved["residuals"]]
            base = {"question_id": r["question_id"], "variant_id": r["variant_id"],
                    "generated_text": r["generated_text"], "reviewed_correct": r["reviewed_correct"]}
            all_rows.append({**base, "context_kind": "prompt", "context": "original final prompt position; no answer tokens added",
                             "shared_prefix_ids": [], "shared_prefix": "", "curves": curves(backend, states, candidates)})
            del states
            for g, w, n in conditional:
                prefix = g["answer_token_ids"][:n]
                conditioned = backend.baseline(r["prompt_token_ids"], prefix)
                all_rows.append({**base, "context_kind": "conditional", "context": "teacher-forced shared prefix",
                                 "shared_prefix_ids": prefix, "shared_prefix": backend.tokenizer.decode(prefix),
                                 "curves": curves(backend, conditioned["states"], [g, w], n)})
                del conditioned
            backend.clear()
        print(f"Compared {spec['question_id']}", flush=True)
    write_json(run / "candidate_spec.json", specs)
    write_json(run / "candidate_exclusions.json", excluded)
    write_jsonl(run / "candidate_curves.jsonl", all_rows)


if __name__ == "__main__":
    main()
