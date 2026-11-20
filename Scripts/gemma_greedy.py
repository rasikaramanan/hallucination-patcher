"""Run Gemma greedy on all 12,000 TriviaQA prompts on the study pod.

Full run: python -I Scripts/gemma_greedy.py
Pilot: python -I Scripts/gemma_greedy.py --limit 12 --out Runs/gemma_greedy/pilot_12
Resume with the identical command. Records are atomic; changed manifests refuse resume.
No hidden-state dataset is collected by this script.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("original", "lexical", "syntactic", "formal", "conversational", "reordered")
MAX_NEW_TOKENS = 48
EXPECTED_GPU = "NVIDIA RTX 4000 Ada Generation"
INPUT_HASHES = {
    "questions_2000.jsonl": "30ddab5f19d4cc7dc719efbc82dc7ee480c4c7821f31459bfae262fa65428d15",
    "paraphrases_10000.jsonl": "5bde210a307d1352b0c0512a67d0c54d0c8b7073efac284cf075852e7b1ee72b",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["question_id"] + "__" + row["variant_id"]


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def bind_manifest(out, manifest):
    path = out / "run_manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(old) | set(manifest) if old.get(k) != manifest.get(k))
        require(not changed, f"Resume refused: manifest differs in {changed}. Use a fresh --out.")
    else:
        require(not any(out.iterdir()), f"Output contains files without a manifest: {out}")
        write_json(path, manifest)


def load_inputs(data):
    for name, digest in INPUT_HASHES.items():
        require(sha(data / name) == digest, f"Frozen input hash mismatch: {name}")
    qrows = read_jsonl(data / "questions_2000.jsonl")
    prows = read_jsonl(data / "paraphrases_10000.jsonl")
    questions = {r["question_id"]: r for r in qrows}
    paraphrases = {(r["question_id"], r["variant_id"]): r["question"] for r in prows}
    require(len(qrows) == len(questions) == 2000, "Expected 2,000 unique questions")
    require(len(prows) == len(paraphrases) == 10000, "Expected 10,000 unique paraphrases")
    expected = {(qid, style) for qid in questions for style in STYLES[1:]}
    require(set(paraphrases) == expected, "Paraphrase keys do not match the five required styles")
    prompts = [{"question_id": qid, "variant_id": style,
                "question": questions[qid]["question"] if style == "original" else paraphrases[qid, style]}
               for qid in sorted(questions) for style in STYLES]
    return questions, prompts


def generate_one(lm, ids, prefill, step):
    import torch

    with torch.inference_mode():
        cache = prefill(lm, ids[:-1])
        current, tokens, steps, finish = ids[-1], [], [], "length"
        for _ in range(MAX_NEW_TOKENS):
            logits, cache, _ = step(lm, current, cache, capture=False)
            # Preserve the previous studies' native BF16 subtraction and tie-breaking.
            lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            token = int(torch.argmax(lp[0, -1]).item())
            if not tokens:
                raw_top = int(logits[0, -1].float().argmax().item())
            tokens.append(token)
            steps.append({"logprob": float(lp[0, -1, token].item())})
            if token in lm.stop_ids:
                finish = "stop"
                break
            current = token
        text = lm.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {"generated_text": text, "generated_token_ids": tokens, "finish_reason": finish,
            "generation_tokens": len(tokens), "at_token_limit": len(tokens) >= MAX_NEW_TOKENS,
            "steps": steps, "first_token_raw_logits_argmax": raw_top,
            "first_token_matches_raw_argmax": tokens[0] == raw_top}


def validate_record(row, prompt, ids, binding):
    require(all(row.get(k) == v for k, v in prompt.items()), "Saved prompt identity differs")
    require(row.get("manifest_sha256") == binding and row.get("arm") == "greedy",
            "Saved record belongs to another run")
    require(row.get("prompt_token_ids") == ids, "Saved prompt token IDs differ")
    tokens = row.get("generated_token_ids", [])
    require(0 < len(tokens) <= MAX_NEW_TOKENS and len(tokens) == row.get("generation_tokens"),
            "Saved response is incomplete")


def summarize(rows, selected_count):
    n = len(rows)
    correct = sum(r["strict_exact_match"] for r in rows)
    return {"model": "gemma", "arm": "greedy", "complete": n == 12000,
            "selected_complete": n == selected_count, "pilot": selected_count != 12000,
            "n_prompts": n, "n_prompts_in_set": 12000, "n_prompts_selected": selected_count,
            "n_questions": len({r["question_id"] for r in rows}), "strict_correct": correct,
            "strict_accuracy": correct / n if n else None,
            "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
            "at_token_limit": sum(r["at_token_limit"] for r in rows),
            "first_token_raw_argmax_mismatches": sum(not r["first_token_matches_raw_argmax"] for r in rows),
            "per_variant": {v: {"n": len(group), "strict_correct": sum(r["strict_exact_match"] for r in group)}
                            for v in STYLES for group in [[r for r in rows if r["variant_id"] == v]]}}


def export(out, rows, selected_count):
    tmp = out / "responses.jsonl.tmp"
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, out / "responses.jsonl")
    fields = ["question_id", "variant_id", "question", "generated_text", "strict_exact_match",
              "clean_exact_match", "alias_contains", "at_token_limit", "generation_tokens"]
    tmp = out / "answers.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out / "answers.csv")
    summary = summarize(rows, selected_count)
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="Pilot only; requires its own explicit --out")
    args = parser.parse_args()
    require(args.limit is None or 0 < args.limit < 12000, "Pilot --limit must be between 1 and 11999")
    require(args.limit is None or args.out is not None, "A pilot requires its own explicit --out")
    default_out = ROOT / "Runs/gemma_greedy/all"
    out = (args.out or default_out).resolve()
    require(args.limit is None or out != default_out.resolve(), "Never use --limit in the full-run output")
    questions, prompts = load_inputs(args.data)
    selected = prompts[:args.limit] if args.limit is not None else prompts

    # Load the study module first so cuBLAS determinism is configured before CUDA use.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from load_models import (GEMMA, SYSTEM_PROMPT, MAX_PROMPT_TOKENS, SEED,
                             load, prefill, prompt_ids, self_check, step)
    from scoring import score_answer
    import torch

    require(torch.cuda.is_available(), "Run this on the RTX 4000 Ada pod")
    device = torch.cuda.get_device_name()
    require(device == EXPECTED_GPU, f"Expected {EXPECTED_GPU}, found {device}")
    lm = load("gemma", local_files_only=True)
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "numpy", "jinja2", "regex")}
    manifest = {"schema_version": 1, "model_id": GEMMA.model_id, "revision": GEMMA.revision,
                "arm": {"arm": "greedy", "rule": "argmax of native-BF16 log-softmax of final logits"},
                "set": "all", "pilot": args.limit is not None, "limit": args.limit,
                "n_prompts": len(prompts), "n_selected": len(selected),
                "prompt_keys_sha256": hashlib.sha256("\n".join(map(key, selected)).encode()).hexdigest(),
                "seed": SEED, "system_prompt": SYSTEM_PROMPT, "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_new_tokens": MAX_NEW_TOKENS, "stop_ids": sorted(lm.stop_ids),
                "chat_template_sha256": GEMMA.chat_template_sha256, "dtype": "bfloat16",
                "attention": "eager", "use_kernels": False, "tf32": False,
                "deterministic_algorithms": True, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "versions": versions, "python": platform.python_version(), "platform": platform.platform(),
                "device": device, "compute_capability": list(torch.cuda.get_device_capability()),
                "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "inputs_sha256": {name: sha(args.data / name) for name in INPUT_HASHES},
                "code_sha256": {name: sha(Path(__file__).parent / name)
                                for name in ("gemma_greedy.py", "load_models.py", "scoring.py")}}
    out.mkdir(parents=True, exist_ok=True)
    bind_manifest(out, manifest)
    binding = sha(out / "run_manifest.json")
    records = out / "records"
    records.mkdir(exist_ok=True)
    expected_files = {key(p) + ".json" for p in selected}
    require(not {p.name for p in records.glob("*.json")} - expected_files, "Unexpected saved record IDs")
    print("self_check:", self_check(lm, prompt_ids(lm, selected[0]["question"])), flush=True)
    print(f"Gemma greedy: {len(selected)} prompts -> {out}", flush=True)
    rows, new, start = [], 0, time.monotonic()
    try:
        for i, prompt in enumerate(selected, 1):
            ids = prompt_ids(lm, prompt["question"])
            path = records / (key(prompt) + ".json")
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                validate_record(row, prompt, ids, binding)
            else:
                began = time.monotonic()
                result = generate_one(lm, ids, prefill, step)
                answer = questions[prompt["question_id"]]["answer"]
                row = {**prompt, "arm": "greedy", "canonical_answer": answer["value"],
                       "prompt_token_ids": ids, **result, **score_answer(result["generated_text"], answer),
                       "manifest_sha256": binding, "seconds": time.monotonic() - began}
                write_json(path, row)
                new += 1
            rows.append(row)
            if i % 25 == 0 or i == len(selected):
                elapsed = time.monotonic() - start
                eta = elapsed / new * (len(selected) - i) if new else 0
                print(f"{i}/{len(selected)} ({new} new), {elapsed:.0f}s elapsed, ~{eta:.0f}s left", flush=True)
    except KeyboardInterrupt:
        export(out, rows, len(selected))
        print("Interrupted; finished records are saved. Resume with the identical command.", flush=True)
        raise
    summary = export(out, rows, len(selected))
    print(json.dumps(summary, indent=2), flush=True)
    print("OK: pilot complete." if args.limit else "OK: Gemma greedy complete.", flush=True)


if __name__ == "__main__":
    main()
