"""Turn the full greedy run into the reference tables, in the same schemas as the Gemma files.

Input:  Runs/greedy/all/  (generate.py --arm greedy --set all; must be complete, 12,000 prompts)
Output (Numerical/):
  answers.csv                    question_id, variant_id, question, canonical_answer, generated_text,
                                 strict_exact_match, clean_exact_match, finish_reason, at_token_limit
  answer_question_metrics.json   one entry per question: correct / clean_correct (6 wordings, fixed order),
                                 n_correct, n_distinct_answers (distinct normalized answers),
                                 changed_answer_pairs (wordings whose normalized answer differs from the
                                 original's), correct_to_incorrect / incorrect_to_correct (vs the original),
                                 source_flagged (in quality_flags source_issues). These definitions reproduce
                                 the Gemma file exactly on all 2,000 questions.
  experiment_settings.json       model, revision, template hash, layers, stop IDs, versions, hardware

Checks: run complete, manifest matches the pinned model, every label re-scored with scoring.py.
Never overwrites an existing file with different content. Run on the pod (imports load_model):
  python -I Scripts/export_greedy.py
"""
import csv
import io
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

from config import MODEL_ID, REVISION, parse_config  # noqa: E402
from generate import MAX_NEW_TOKENS, STYLES, read_jsonl  # noqa: E402
from load_model import (CHAT_TEMPLATE_SHA256, HIDDEN_SIZE, LAYER_TYPES, MAX_PROMPT_TOKENS, N_LAYERS,  # noqa: E402
                        SEED, STOP_IDS, SYSTEM_PROMPT, require)
from scoring import normalize, score_answer  # noqa: E402

COLUMNS = ["question_id", "variant_id", "question", "canonical_answer", "generated_text",
           "strict_exact_match", "clean_exact_match", "finish_reason", "at_token_limit"]


def write_new(path, text):
    """Write text, or confirm an existing file is byte-identical. Never overwrite different content."""
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == text.encode("utf-8"), f"{path} exists with different content; not overwriting.")
        print(f"{path.name}: unchanged")
        return
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)
    print(f"{path.name}: written")


def main():
    config = parse_config(["paths"], description=__doc__)
    run = config.runs / "greedy" / "all"
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    require(summary["complete"] and summary["n_prompts"] == 12000, "The greedy run is not complete.")
    require(manifest["model_id"] == MODEL_ID and manifest["revision"] == REVISION, "Run is for another model or revision.")
    require(manifest["stop_ids"] == sorted(STOP_IDS) and manifest["max_new_tokens"] == MAX_NEW_TOKENS, "Run settings differ.")

    questions = {r["question_id"]: r for r in read_jsonl(config.data / "questions_2000.jsonl")}
    flags = json.loads((config.data / "quality_flags.json").read_text(encoding="utf-8"))
    rows = {(r["question_id"], r["variant_id"]): r for r in read_jsonl(run / "responses.jsonl")}
    require(len(rows) == 12000 and set(rows) == {(q, s) for q in questions for s in STYLES}, "Prompts missing or duplicated.")
    for (qid, _), r in rows.items():
        s = score_answer(r["generated_text"], questions[qid]["answer"])
        require(s["strict_exact_match"] == r["strict_exact_match"] and s["clean_exact_match"] == r["clean_exact_match"],
                f"Re-scoring disagrees for {qid}.")

    order = [(q, s) for q in sorted(questions) for s in STYLES]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for k in order:
        r = rows[k]
        w.writerow([r["question_id"], r["variant_id"], r["question"], r["canonical_answer"], r["generated_text"],
                    r["strict_exact_match"], r["clean_exact_match"], r["finish_reason"], r["at_token_limit"]])

    metrics = []
    for qid in sorted(questions):
        rs = [rows[(qid, s)] for s in STYLES]
        t = [normalize(r["generated_text"]) for r in rs]
        c = [r["strict_exact_match"] for r in rs]
        metrics.append({"question_id": qid, "source_flagged": qid in flags["source_issues"], "correct": c,
                        "clean_correct": [r["clean_exact_match"] for r in rs], "n_correct": sum(c),
                        "n_distinct_answers": len(set(t)), "changed_answer_pairs": sum(x != t[0] for x in t[1:]),
                        "correct_to_incorrect": sum(c[0] and not x for x in c[1:]),
                        "incorrect_to_correct": sum((not c[0]) and x for x in c[1:])})

    settings = {
        "model_id": MODEL_ID, "model_revision": REVISION, "backend": "cuda",
        "packages": manifest["versions"], "dtype": "bfloat16", "probability_dtype": "float32",
        "system_prompt": SYSTEM_PROMPT, "system_prompt_placement": "system message -> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]",
        "tokenizer": "AutoTokenizer(fix_mistral_regex=True); matches mistral-common tekken.json on all 12,000 prompts",
        "loading": "Ministral3ForCausalLM, text decoder only (language_model.* keys remapped; vision tower not loaded)",
        "temperature": 0, "generation_seed": SEED, "max_new_tokens": MAX_NEW_TOKENS,
        "max_prompt_tokens": MAX_PROMPT_TOKENS, "batch_size": 1, "eos_token_ids": sorted(STOP_IDS),
        "execution": "eager attention; prefill prompt[:-1] then cached single-token steps; native BF16 greedy "
                     "log-softmax; BF16 projection and float32 probability readout",
        "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN_SIZE, "layer_types": LAYER_TYPES,
        "model_label": "Ministral 3 3B Instruct 2512 (BF16)",
        "hardware": {"platform": platform.platform(), "architecture": platform.machine(), "device": manifest["device"],
                     "cuda_runtime": torch.version.cuda,
                     "compute_capability": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None},
        "chat_template_sha256": CHAT_TEMPLATE_SHA256, "n_prompts": 12000, "n_questions": 2000, "layers": N_LAYERS,
        "pair_selection_seed": 42, "bootstrap": {"seed": 42, "draws": 2000, "unit": "question group"},
        "greedy_run_manifest_sha256": __import__("hashlib").sha256((run / "run_manifest.json").read_bytes()).hexdigest(),
    }

    out = config.numerical
    out.mkdir(parents=True, exist_ok=True)
    write_new(out / "answers.csv", buf.getvalue())
    write_new(out / "answer_question_metrics.json", json.dumps(metrics, ensure_ascii=False, indent=1) + "\n")
    write_new(out / "experiment_settings.json", json.dumps(settings, ensure_ascii=False, indent=1) + "\n")
    n = [g["n_correct"] for g in metrics]
    print(f"correct {sum(n)}/12000 | always correct {n.count(6)} | mixed {sum(0 < x < 6 for x in n)} | "
          f"always wrong {n.count(0)} | source-flagged {sum(g['source_flagged'] for g in metrics)}")


if __name__ == "__main__":
    main()
