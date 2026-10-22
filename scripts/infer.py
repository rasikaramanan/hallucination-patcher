"""Greedy inference and generation-aligned standard logit lens on frozen prompts."""
import argparse
import numpy as np
from common import (bind_manifest, frozen_inputs, identity, key, load_backend, output_dir,
                    prompt_ids, read_json, require, run_manifest, write_csv, write_json, write_jsonl)


def layer_metrics(backend, row, states, answer):
    tokenizer = backend.tokenizer
    forms = [answer["value"], " " + answer["value"]]
    first_ids = sorted({tokenizer.encode(s, add_special_tokens=False)[0] for s in forms})
    alias_ids = sorted({ids[0] for a in [answer["value"], *answer["aliases"]] for s in [a, " " + a]
                        for ids in [tokenizer.encode(s, add_special_tokens=False)] if len(ids) == 1})
    rows = []
    for number, state in enumerate(states, 1):
        z, lp = backend.distribution(backend.readout(state))
        require(np.isfinite(z).all() and np.isfinite(lp).all(), "Nonfinite lens readout.")
        best = max(first_ids, key=lambda i: z[i])
        masked = z.copy()
        masked[first_ids] = -np.inf
        generated = row["generated_token_ids"][0]
        rows.append({"question_id": row["question_id"], "variant_id": row["variant_id"],
                     "layer": number, "block_type": backend.block_types[number - 1],
                     "canonical_first_token_rank": int(np.count_nonzero(z > z[best]) + 1),
                     "canonical_first_token_logprob": float(lp[best]),
                     "canonical_first_token_margin": float(z[best] - masked.max()),
                     "best_single_token_alias_rank": min((int(np.count_nonzero(z > z[i]) + 1) for i in alias_ids), default=None),
                     "best_single_token_alias_logprob": max((float(lp[i]) for i in alias_ids), default=None),
                     "generated_first_token_rank": int(np.count_nonzero(z > z[generated]) + 1),
                     "generated_first_token_logprob": float(lp[generated])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--question-ids", help="Comma-separated evaluation question IDs; all six variants are retained.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    questions, prompts = frozen_inputs()
    if args.question_ids:
        selected = set(args.question_ids.split(","))
        require(selected <= {r["question_id"] for r in prompts}, "Choose IDs from the fixed evaluation subset.")
        prompts = [r for r in prompts if r["question_id"] in selected]
    out = output_dir(args.out)
    backend = load_backend(args.backend, args.model)
    bind_manifest(out / "run_manifest.json", run_manifest(backend, [key(r) for r in prompts]))
    (out / "records").mkdir(exist_ok=True)
    (out / "activations").mkdir(exist_ok=True)
    all_rows, all_layers = [], []
    for r in prompts:
        dest = out / "records" / (key(r) + ".json")
        activation = out / "activations" / (key(r) + ".npz")
        ids = prompt_ids(backend.tokenizer, r["question"], backend.profile)
        if dest.exists():
            saved = read_json(dest)
            require(saved["prompt_token_ids"] == ids and identity(saved) == saved["response_sha256"] and activation.exists(), "Incomplete or changed record.")
        else:
            saved = {"question_id": r["question_id"], "variant_id": r["variant_id"],
                     "prompt_token_ids": ids, **backend.generate(ids)}
            base = backend.baseline(ids)
            first, lp = backend.greedy(base["logits"])
            require(first == saved["generated_token_ids"][0], "Capture does not match generated first token.")
            require(lp == saved["generated_token_logprobs"][0], "Capture does not match generated first logprob.")
            require(len(base["states"]) == backend.n_layers, "Unexpected complete-block capture count.")
            residuals = np.stack([backend.to_numpy(s) for s in base["states"]])
            require(residuals.shape == (backend.n_layers, backend.hidden_size) and np.isfinite(residuals).all(), "Invalid residual capture.")
            np.savez_compressed(activation, residuals=residuals, prompt_token_ids=np.array(ids, dtype=np.int32))
            saved["validation"] = {"final_logit_error": 0.0, "first_token_matches": True, "first_logprob_error": 0.0,
                                   "residual_dtype": "bfloat16", "cache_state_dtypes": base["cache_dtypes"]}
            saved["response_sha256"] = identity(saved)
            saved["layer_metrics"] = layer_metrics(backend, saved, base["states"], questions[r["question_id"]]["answer"])
            write_json(dest, saved)
            del base
        all_layers.extend(saved["layer_metrics"])
        all_rows.append({k: v for k, v in saved.items() if k != "layer_metrics"})
        backend.clear()
        print(f"{len(all_rows)}/{len(prompts)} {key(r)}", flush=True)
    write_jsonl(out / "responses.jsonl", all_rows)
    write_csv(out / "layer_metrics.csv", all_layers)


if __name__ == "__main__":
    main()
