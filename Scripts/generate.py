"""Generate and score answers for one decoding arm on one question set (resumable).

The engine is shared by every arm, so the token-selection rule in Scripts/arms/ is the
only thing that differs between arms. For each prompt (6 wordings per question):
prompt -> prefill all but the last prompt token -> up to 48 single-token steps, each
chosen by the arm -> stop on the model's stop IDs (Ministral: 2) -> decode -> exact-match score.
All options are defined in config.py.

Examples (from the My_workflow folder):
  python Scripts/generate.py --check --set tuning                 # sanity checks, writes nothing
  python Scripts/generate.py --arm greedy --set mixed             # reproduce the reference greedy run
  python Scripts/generate.py --arm dola-fixed --layer 15 --set test
  python Scripts/generate.py --arm dola-dynamic --bucket 13-18 --set tuning
  python Scripts/generate.py --arm dola-random --set test

Output (default Runs/<arm tag>/<set>/):
  run_manifest.json   arm settings, versions, GPU, input/code hashes; resuming requires a match
  records/            one JSON per finished prompt, so a dropped connection loses nothing
  responses.jsonl     all rows, written at the end of every run (complete or not)
  summary.json        exact match overall and per wording, stop reasons, DoLa step statistics,
                      agreement with the reference greedy answers in Numerical/answers.csv
                      (skipped, with a note, when that file does not exist yet)
  differs_from_reference.jsonl   rows whose text differs from the reference greedy answer
"""
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find arms/, config.py, load_model.py, scoring.py

from arms import ARMS  # noqa: E402
from arms.dola_dynamic import DolaDynamic  # noqa: E402
from arms.dola_fixed import DolaFixed  # noqa: E402
from arms.greedy import Greedy  # noqa: E402
from config import ARM_NAMES, MODEL_ID, REVISION, parse_config  # noqa: E402
from load_model import (check_settings_file, installed_versions, load_from_config, prefill,  # noqa: E402
                        prompt_ids, require, self_check, step)
from scoring import normalize, score_answer  # noqa: E402

STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
MAX_NEW_TOKENS = 48
CODE_FILES = ["config.py", "load_model.py", "scoring.py", "generate.py", "arms/__init__.py", "arms/greedy.py",
              "arms/dola_common.py", "arms/dola_fixed.py", "arms/dola_dynamic.py", "arms/dola_random.py"]


# ---------- inputs ----------

def read_jsonl(path):
    # Read line by line: some strings contain Unicode separators that str.splitlines() would split on.
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(data_dir):
    questions = {r["question_id"]: r for r in read_jsonl(Path(data_dir) / "questions_2000.jsonl")}
    paraphrases = {(r["question_id"], r["variant_id"]): r["question"]
                   for r in read_jsonl(Path(data_dir) / "paraphrases_10000.jsonl")}
    require(len(questions) == 2000 and len(paraphrases) == 10000, "Expected 2,000 questions and 10,000 paraphrases.")
    return questions, paraphrases


def set_ids(name, split, questions):
    if name == "all":
        return sorted(questions)
    if name == "mixed":
        return sorted(split["tuning"] + split["test"] + split["test_only"]["mixed_unpatched"])
    if name in ("tuning", "test"):
        return sorted(split[name])
    return sorted(split["test_only"][name])


def build_prompts(ids, questions, paraphrases):
    """Sorted question IDs x the six wordings in fixed order (same order as answers.csv)."""
    return [{"question_id": qid, "variant_id": style,
             "question": questions[qid]["question"] if style == "original" else paraphrases[(qid, style)]}
            for qid in sorted(ids) for style in STYLES]


def key(row):
    return row["question_id"] + "__" + row["variant_id"]


def read_reference(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {key(r): r for r in csv.DictReader(f)}


# ---------- generation ----------

@torch.inference_mode()
def generate_one(lm, arm, ids):
    """Greedy-style loop over one prompt; the arm picks every token."""
    cache = prefill(lm, ids[:-1])
    current, tokens, steps, finish = ids[-1], [], [], "length"
    for _ in range(MAX_NEW_TOKENS):
        logits, cache, states = step(lm, current, cache, capture=arm.needs_layers)
        token, info = arm.choose(lm, logits, states)
        tokens.append(token)
        steps.append(info)
        if token in lm.stop_ids:
            finish = "stop"
            break
        current = token
    # Same decoding as the reference CUDA run; stop tokens are special and are dropped from the text.
    text = lm.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {"generated_text": text, "generated_token_ids": tokens, "finish_reason": finish,
            "generation_tokens": len(tokens), "at_token_limit": len(tokens) >= MAX_NEW_TOKENS, "steps": steps}


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def bind_manifest(out, manifest):
    path = out / "run_manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(old) | set(manifest) if old.get(k) != manifest.get(k))
        require(not changed, f"{path} differs in {changed}. Settings, inputs, code, versions or GPU changed; "
                             "use a new --out instead of resuming.")
    else:
        write_json(path, manifest)


def run(lm, arm, prompts, questions, out, manifest, reference_path, limit=None, log_every=25):
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    bind_manifest(out, manifest)
    todo = prompts[:limit] if limit else prompts
    rows, new, start = [], 0, time.monotonic()
    for index, prompt in enumerate(todo, 1):
        ids = prompt_ids(lm, prompt["question"])
        path = out / "records" / (key(prompt) + ".json")
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            require(row["arm"] == arm.tag() and row["prompt_token_ids"] == ids, f"Saved record {path.name} belongs to another run.")
        else:
            arm.start_prompt(prompt["question_id"], prompt["variant_id"])
            began = time.monotonic()
            answer = questions[prompt["question_id"]]["answer"]
            result = generate_one(lm, arm, ids)
            row = {**prompt, "arm": arm.tag(), "canonical_answer": answer["value"], "prompt_token_ids": ids,
                   **result, **score_answer(result["generated_text"], answer), "seconds": time.monotonic() - began}
            write_json(path, row)
            new += 1
        rows.append(row)
        if index % log_every == 0 or index == len(todo):
            elapsed = time.monotonic() - start
            eta = elapsed / max(new, 1) * (len(todo) - index) if new else 0
            print(f"{index}/{len(todo)} prompts ({new} new) {elapsed:.0f}s elapsed, ~{eta:.0f}s left", flush=True)
    summary = summarize(rows, arm, len(prompts))
    reference, differs = compare_reference(rows, reference_path)
    summary["reference_greedy"] = reference
    write_jsonl(out / "responses.jsonl", rows)
    write_jsonl(out / "differs_from_reference.jsonl", differs)
    write_json(out / "summary.json", summary)
    return rows, summary


# ---------- summaries ----------

def summarize(rows, arm, n_total):
    n = len(rows)
    summary = {"arm": arm.config(), "tag": arm.tag(), "complete": n == n_total, "n_prompts": n, "n_prompts_in_set": n_total,
               "n_questions": len({r["question_id"] for r in rows}),
               "strict_correct": sum(r["strict_exact_match"] for r in rows),
               "clean_correct": sum(r["clean_exact_match"] for r in rows),
               "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
               "at_token_limit": sum(r["at_token_limit"] for r in rows),
               "mean_generated_tokens": sum(r["generation_tokens"] for r in rows) / n if n else None}
    summary["strict_accuracy"] = summary["strict_correct"] / n if n else None
    summary["per_variant"] = {v: {"n": len(p), "strict_correct": sum(r["strict_exact_match"] for r in p)}
                              for v in STYLES for p in [[r for r in rows if r["variant_id"] == v]] if p}
    if arm.needs_layers:
        steps = [s for r in rows for s in r["steps"]]
        summary["dola_steps"] = {"n_steps": len(steps),
                                 "changed_vs_greedy_rule": sum(s["changed"] for s in steps),
                                 "single_plausible_token": sum(s["n_plausible"] == 1 for s in steps),
                                 "layer_counts": {str(k): v for k, v in sorted(Counter(s["layer"] for s in steps).items())}}
        summary["prompts_with_any_changed_step"] = sum(any(s["changed"] for s in r["steps"]) for r in rows)
    return summary


def compare_reference(rows, path):
    """Agreement with the reference greedy answers. For greedy this is the reproduction check;
    for DoLa arms it counts how many answers DoLa changed relative to reference greedy."""
    if not Path(path).is_file():
        return {"status": f"{path} not found"}, []
    ref = read_reference(path)
    require(all(key(r) in ref for r in rows), "Some prompts are missing from the reference answers.csv.")
    same_text = same_norm = same_label = 0
    differs = []
    for r in rows:
        old = ref[key(r)]
        same_text += r["generated_text"] == old["generated_text"]
        same_norm += normalize(r["generated_text"]) == normalize(old["generated_text"])
        same_label += str(r["strict_exact_match"]) == old["strict_exact_match"]
        if r["generated_text"] != old["generated_text"]:
            differs.append({"question_id": r["question_id"], "variant_id": r["variant_id"],
                            "reference_text": old["generated_text"], "new_text": r["generated_text"],
                            "reference_correct": old["strict_exact_match"] == "True", "new_correct": r["strict_exact_match"]})
    return {"compared": len(rows), "identical_text": same_text, "identical_normalized_text": same_norm,
            "identical_label": same_label,
            "reference_correct": sum(ref[key(r)]["strict_exact_match"] == "True" for r in rows)}, differs


# ---------- checks ----------

@torch.inference_mode()
def run_checks(lm, prompts, layer, reference_path):
    """Step-level checks along each greedy path. Three DoLa settings must pick the greedy token at
    every step: contrast off, alpha=1 (fixed), alpha=1 (dynamic). The only allowed difference is an
    exact tie between the two tokens, in the logits or in greedy's BF16 log-probabilities, because
    ties are broken differently (greedy: first index; DoLa: by the contrast). Also runs the loader's
    readout checks and compares the greedy texts with the reference answers.csv."""
    print("self_check:", self_check(lm, prompt_ids(lm, prompts[0]["question"])))
    n = lm.n_layers
    variants = [(f"dola-fixed L{layer}, contrast off", DolaFixed(layer, 0.1, use_contrast=False)),
                (f"dola-fixed L{layer}, alpha=1", DolaFixed(layer, 1.0)),
                (f"dola-dynamic 2-{n - 1}, alpha=1", DolaDynamic((2, n - 1), 1.0))]
    greedy = Greedy()
    counts = {name: Counter() for name, _ in variants}
    failures, texts = [], {}
    for prompt in prompts:
        ids = prompt_ids(lm, prompt["question"])
        for _, arm in variants:
            arm.start_prompt(prompt["question_id"], prompt["variant_id"])
        cache, current, path = prefill(lm, ids[:-1]), ids[-1], []
        for t in range(MAX_NEW_TOKENS):
            logits, cache, states = step(lm, current, cache, capture=True)
            g, _ = greedy.choose(lm, logits, states)
            lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            for name, arm in variants:
                v, _ = arm.choose(lm, logits, states)
                if v == g:
                    counts[name]["same"] += 1
                elif bool(lp[0, -1, v] == lp[0, -1, g]) or bool(logits[0, -1, v] == logits[0, -1, g]):
                    counts[name]["exact tie"] += 1
                else:
                    counts[name]["DIFFERENT"] += 1
                    failures.append((key(prompt), t, name, g, v))
            path.append(g)
            if g in lm.stop_ids:
                break
            current = g
        texts[key(prompt)] = lm.tokenizer.decode(path, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    for name, _ in variants:
        print(f"{name}: {dict(counts[name])} steps")
    for item in failures[:20]:
        print("  DIFFERENT (prompt, step, check, greedy token, DoLa token):", item)
    if Path(reference_path).is_file():
        ref = read_reference(reference_path)
        same = sum(ref[k]["generated_text"] == text for k, text in texts.items() if k in ref)
        print(f"greedy vs reference answers.csv: {same}/{len(texts)} identical texts")
    ok = not failures
    print("CHECKS PASSED" if ok else "CHECKS FAILED: fix the DoLa code before running any arm.")
    return ok


# ---------- CLI ----------

def main():
    config = parse_config(["paths", "model", "run", "dola"], description=__doc__).check_run()
    require(sorted(ARMS) == sorted(ARM_NAMES), "config.ARM_NAMES and arms.ARMS disagree.")
    check_settings_file(config.settings_file)
    questions, paraphrases = load_inputs(config.data)
    if config.question_set:
        require(config.split_file.is_file() or config.question_set == "all",
                f"{config.split_file} is missing; run Scripts/split.py first.")
        split = json.loads(config.split_file.read_text(encoding="utf-8")) if config.split_file.is_file() else None
        ids = set_ids(config.question_set, split, questions)
    else:
        ids = sorted(set(config.question_ids.split(",")))
        require(all(q in questions for q in ids), "Unknown question ID in --question-ids.")
    prompts = build_prompts(ids, questions, paraphrases)

    lm = load_from_config(config)
    if config.check:
        layer = config.layer or lm.n_layers // 2
        sys.exit(0 if run_checks(lm, prompts[:config.limit or 12], layer, config.reference_answers) else 1)

    arm = ARMS[config.arm](config, lm.n_layers)
    set_name = config.question_set or "custom"
    out = config.out or config.runs / arm.tag() / set_name
    inputs = [config.data / "questions_2000.jsonl", config.data / "paraphrases_10000.jsonl", config.split_file]
    manifest = {"model_id": MODEL_ID, "revision": REVISION, "arm": arm.config(), "tag": arm.tag(),
                "set": set_name, "n_prompts": len(prompts),
                "prompt_keys_sha256": hashlib.sha256("\n".join(map(key, prompts)).encode()).hexdigest(),
                "max_new_tokens": MAX_NEW_TOKENS, "stop_ids": sorted(lm.stop_ids), "versions": installed_versions(),
                "device": torch.cuda.get_device_name() if lm.device.type == "cuda" else str(lm.device),
                "inputs_sha256": {f.name: sha256(f) for f in inputs if f.is_file()},
                "code_sha256": {name: sha256(Path(__file__).parent / name) for name in CODE_FILES}}
    print(f"{arm.tag()} on {set_name}: {len(prompts)} prompts -> {out}")
    _, summary = run(lm, arm, prompts, questions, out, manifest, config.reference_answers, config.limit)
    ref = summary["reference_greedy"]
    print(f"exact match {summary['strict_correct']}/{summary['n_prompts']} "
          f"({summary['strict_accuracy']:.4f}); stops {summary['finish_reasons']}; complete: {summary['complete']}")
    if "compared" in ref:
        print(f"vs reference greedy: identical text {ref['identical_text']}/{ref['compared']}, "
              f"identical label {ref['identical_label']}/{ref['compared']}; reference correct {ref['reference_correct']}")


if __name__ == "__main__":
    main()
