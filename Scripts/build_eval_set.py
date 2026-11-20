"""Build the pre-registered evaluation items and design from frozen CPU-side inputs.

Run: python -I Scripts/build_eval_set.py
No models/tokenizers imported; no activation collection. Different existing outputs refuse overwrite.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma_greedy import load_inputs, read_jsonl, key, summarize, validate_record  # noqa: E402
from scoring import normalize, score_answer  # noqa: E402
from prepare_lima import normalized as overlap_normalize  # noqa: E402
from study_design import GPU, MODELS, SEED, SYSTEM_PROMPT, protocol  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("original", "lexical", "syntactic", "formal", "conversational", "reordered")
SCORER_SHA = "51911bc69939988e4522b2ebc327d360f18295c9c87016cd6391e869f6b7b1d6"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def response_problem(row):
    text = row["generated_text"].strip()
    if row["at_token_limit"]:
        return "B1 at 48-token limit"
    if not normalize(text):
        return "B2 empty after normalization"
    if "\n" in text or len(text.split()) > 8:
        return "B3 line break or more than 8 words"
    return None


def text_pair_problem(correct, wrong, answer):
    if score_answer(wrong["generated_text"], answer)["alias_contains"]:
        return "C1 wrong answer contains accepted answer form"
    c, w = normalize(correct["generated_text"]), normalize(wrong["generated_text"])
    if f" {c} " in f" {w} " or f" {w} " in f" {c} ":
        return "C2 one normalized answer contains the other"
    return None


def first_token_pair_ok(c, w):
    return bool(c and w and c[0] != w[0] and c[0] not in MODELS["ministral"]["stop_ids"]
                and w[0] not in MODELS["ministral"]["stop_ids"])


def validate_sources(root):
    questions, prompts = load_inputs(root / "data")
    expected = {key(p): p for p in prompts}
    run = root / "Runs/gemma_greedy/all"
    manifest, summary = read_json(run / "run_manifest.json"), read_json(run / "summary.json")
    require(manifest["model_id"] == MODELS["gemma"]["model_id"] and
            manifest["revision"] == MODELS["gemma"]["revision"] and manifest["device"] == GPU,
            "Gemma run model/revision/device differs")
    require(not manifest["pilot"] and manifest["limit"] is None and manifest["n_selected"] == 12000,
            "Need completed full Gemma run")
    require(manifest["system_prompt"] == SYSTEM_PROMPT and manifest["max_new_tokens"] == 48 and
            manifest["max_prompt_tokens"] == 1024, "Gemma prompt/generation settings differ")
    require(sha(root / "Scripts/scoring.py") == SCORER_SHA, "Frozen scorer changed")
    for name, digest in manifest["code_sha256"].items():
        require(sha(root / "Scripts" / name) == digest, f"Gemma generation source changed: {name}")
    for name, digest in manifest["inputs_sha256"].items():
        require(sha(root / "data" / name) == digest, f"Gemma data changed: {name}")
    grows = read_jsonl(run / "responses.jsonl")
    mrows = read_jsonl(root / "Inputs/ministral/greedy_responses.jsonl")
    binding = sha(run / "run_manifest.json")
    require(len(grows) == 12000 and [key(r) for r in grows] == list(expected), "Gemma keys/order incomplete")
    require(len(list((run / "records").glob("*.json"))) == 12000, "Gemma per-item record count differs")
    gemma = {key(r): r for r in grows}
    ministral = {key(r): r for r in mrows}
    require(len(mrows) == len(ministral) == 12000 and set(ministral) == set(expected), "Ministral keys incomplete")
    for model, rows in (("gemma", gemma), ("ministral", ministral)):
        for k, row in rows.items():
            require(all(row[field] == value for field, value in expected[k].items()), f"Prompt mismatch: {model}:{k}")
            scores = score_answer(row["generated_text"], questions[row["question_id"]]["answer"])
            require(all(row[field] == value for field, value in scores.items()), f"Scoring mismatch: {model}:{k}")
            tokens = row["generated_token_ids"]
            require(0 < len(tokens) <= 48 and len(tokens) == row["generation_tokens"], f"Bad generation: {model}:{k}")
            if model == "gemma":
                validate_record(row, expected[k], row["prompt_token_ids"], binding)
                require(read_json(run / "records" / (k + ".json")) == row, f"Per-item file differs: {k}")
    require(summary == summarize(grows, 12000) and summary["complete"], "Gemma summary differs")
    require(summary["first_token_raw_argmax_mismatches"] == 0, "Gemma greedy/raw top mismatch")
    source_snapshot_changes = []
    for line in (root / "Inputs/SOURCES.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        actual = sha(root / name)
        if name == "requirements.txt" and actual != digest:
            source_snapshot_changes.append({"path": name, "original_sha256": digest, "current_sha256": actual,
                                           "reason": "Remove unused conflicting mistral-common; correct loader command comment"})
        else:
            require(actual == digest, f"Frozen source changed: {name}")
    settings = read_json(root / "Inputs/ministral/experiment_settings.json")
    require(settings["model_id"] == MODELS["ministral"]["model_id"] and
            settings["model_revision"] == MODELS["ministral"]["revision"] and settings["hardware"]["device"] == GPU,
            "Ministral model/revision/device differs")
    require(settings["system_prompt"] == SYSTEM_PROMPT, "Ministral instruction differs")
    sidecar = read_json(root / "Numerical/ministral_answer_tokens.json")
    for name in ("run_manifest.json", "responses.jsonl", "summary.json"):
        require(sidecar["source_hashes"][name] == sha(run / name), f"Token sidecar bound to different {name}")
    for name, digest in sidecar["code_sha256"].items():
        require(sha(root / "Scripts" / name) == digest, f"Token helper source differs: {name}")
    mp = MODELS["ministral"]
    require(all(sidecar[field] == mp[field] for field in ("model_id", "revision", "tokenizer_kwargs", "chat_template_sha256")),
            "Token sidecar model/tokenizer differs")
    require(sidecar["add_special_tokens"] is False and sidecar["strip_text"] is False, "Unexpected answer encoding")
    require(set(sidecar["items"]) == {k for k, row in gemma.items() if row["strict_exact_match"]}, "Token sidecar coverage differs")
    for k, row in sidecar["items"].items():
        require(row["text"] == gemma[k]["generated_text"], f"Token sidecar text differs: {k}")
        require(row["token_ids"] and all(type(t) is int and t >= 0 for t in row["token_ids"]), f"Invalid answer tokens: {k}")
    lima = read_json(root / "Numerical/lima_prepared_v2/manifest.json")
    require(lima["counts"] == {"train": 926, "validation": 103, "test": 300} and not lima["requires_review"],
            "LIMA split requires review")
    require(lima["revision"] == protocol()["lima"]["revision"], "LIMA revision differs")
    for name, digest in lima["input_hashes"].items():
        require(sha(root / "Datasets/lima" / name) == digest, f"Raw LIMA changed: {name}")
    require(sha(root / "Numerical/lima_length_audit/audit.json") == lima["audit_sha256"], "LIMA audit changed")
    lrows = read_jsonl(root / "Numerical/lima_prepared_v2/prompts.jsonl")
    require(len(lrows) == 1329 and len({r["id"] for r in lrows}) == 1329, "LIMA prepared rows incomplete")
    for split, ids in lima["splits"].items():
        require(ids == [r["id"] for r in lrows if r["split"] == split], f"LIMA split order differs: {split}")
    indices = list(range(1030))
    random.Random(SEED).shuffle(indices)
    val = set(indices[:103])
    raw_lima = {f"{split}:{i}": r["conversations"][0] for split in ("train", "test")
                for i, r in enumerate(read_jsonl(root / f"Datasets/lima/{split}.jsonl"))}
    require(set(raw_lima) - {r["id"] for r in lrows} == {"train:547"}, "Unexpected LIMA exclusions")
    require(overlap_normalize(raw_lima["train:547"]) == overlap_normalize(raw_lima["test:83"]), "Reviewed LIMA duplicate differs")
    seen, trivia_texts = set(), {overlap_normalize(p["question"]) for p in prompts}
    for row in lrows:
        prefix, index = row["id"].split(":")
        split = "test" if prefix == "test" else ("validation" if int(index) in val else "train")
        require(row["split"] == split and row["prompt"] == raw_lima[row["id"]], f"LIMA prepared prompt/split changed: {row['id']}")
        require(hashlib.sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"], "LIMA prompt digest differs")
        norm = overlap_normalize(row["prompt"])
        require(norm not in seen and norm not in trivia_texts, "LIMA duplicate or textual overlap with TriviaQA")
        seen.add(norm)
    return questions, prompts, gemma, ministral, sidecar["items"], source_snapshot_changes


def select_items(questions, prompts, gemma, ministral, answer_tokens, flags, review):
    byq = defaultdict(list)
    for prompt in prompts:
        byq[prompt["question_id"]].append(key(prompt))

    def group_problem(qid):
        if qid in flags["source_issues"]:
            return "A1 source issue"
        if qid == "sfq_13685":
            return "A2 scoring-sensitive Boyle question"
        if qid in review:
            return "A3 team review exclusion"
        return None

    primary, secondary, exclusions = [], [], []
    for k in sorted(gemma):
        g, m = gemma[k], ministral[k]
        if not (g["strict_exact_match"] and not m["strict_exact_match"]):
            continue
        qid, answer = g["question_id"], questions[g["question_id"]]["answer"]
        reason = group_problem(qid) or response_problem(g) or response_problem(m) or text_pair_problem(g, m, answer)
        if reason:
            exclusions.append({"item_id": k, "scope": "base", "reason": reason})
            continue
        common = {"item_id": k, "question_id": qid, "variant_id": g["variant_id"],
                  "question": g["question"], "canonical_answer": answer["value"],
                  "gemma_correct_answer": g["generated_text"], "ministral_wrong_answer": m["generated_text"],
                  "wrong_token_id": m["generated_token_ids"][0]}
        correct_keys = []
        for ck in byq[qid]:
            c = ministral[ck]
            if (c["strict_exact_match"] and not response_problem(c) and not text_pair_problem(c, m, answer)
                    and first_token_pair_ok(c["generated_token_ids"], m["generated_token_ids"])):
                correct_keys.append(ck)
        if correct_keys:
            ck = correct_keys[0]
            primary.append({**common, "correct_token_id": ministral[ck]["generated_token_ids"][0],
                            "correct_token_source": "Ministral own correct wording", "correct_key": ck,
                            "eligible_correct_keys": correct_keys, "ministral_correct_answer": ministral[ck]["generated_text"]})
        else:
            exclusions.append({"item_id": k, "scope": "primary", "reason": "No eligible own-correct wording with distinct non-stop first token"})
        tokens = answer_tokens[k]["token_ids"]
        if first_token_pair_ok(tokens, m["generated_token_ids"]):
            secondary.append({**common, "correct_token_id": tokens[0],
                              "correct_token_source": "Gemma correct answer text encoded with Ministral tokenizer",
                              "correct_answer_token_ids": tokens})
        else:
            exclusions.append({"item_id": k, "scope": "secondary", "reason": "Correct/wrong first tokens equal or stop"})
    all_ids = sorted({r["item_id"] for r in primary + secondary})
    rng_wrong, rng_shuffle = random.Random(SEED), random.Random(SEED)
    both_wrong = sorted(k for k, g in gemma.items() if not g["strict_exact_match"] and not ministral[k]["strict_exact_match"]
                        and not group_problem(g["question_id"]) and not response_problem(g) and not response_problem(ministral[k])
                        and not g["alias_contains"] and not ministral[k]["alias_contains"])
    donors = {}
    for k in all_ids:
        qid, g = gemma[k]["question_id"], gemma[k]
        local = [ck for ck in byq[qid] if not gemma[ck]["strict_exact_match"] and not response_problem(gemma[ck])
                 and not text_pair_problem(g, gemma[ck], questions[qid]["answer"])]
        if local:
            wrong, kind = local[0], "same_question"
        else:
            fallback = [ck for ck in both_wrong if gemma[ck]["question_id"] != qid]
            require(fallback, f"No fallback wrong donor for {k}")
            wrong, kind = rng_wrong.choice(fallback), "other_question_both_wrong"
        shuffled = [ck for ck in all_ids if gemma[ck]["question_id"] != qid]
        require(shuffled, f"No other evaluation question to shuffle for {k}")
        donors[k] = {"gemma_right_key": k, "gemma_wrong_key": wrong, "gemma_wrong_kind": kind,
                     "shuffled_key": rng_shuffle.choice(shuffled)}
    for row in primary + secondary:
        row.update(donors[row["item_id"]])
    noops_pool = sorted(k for k, g in gemma.items() if g["strict_exact_match"] and ministral[k]["strict_exact_match"]
                        and not group_problem(g["question_id"]) and not response_problem(g) and not response_problem(ministral[k])
                        and g["generated_token_ids"][0] not in MODELS["gemma"]["stop_ids"]
                        and ministral[k]["generated_token_ids"][0] not in MODELS["ministral"]["stop_ids"])
    require(len(noops_pool) >= 500, "Fewer than 500 eligible both-right no-op prompts; protocol review required")
    noops = [{"item_id": k, "question_id": gemma[k]["question_id"], "variant_id": gemma[k]["variant_id"],
              "correct_token_id": ministral[k]["generated_token_ids"][0]}
             for k in sorted(random.Random(SEED).sample(noops_pool, 500))]
    gemma_keys = sorted(set(all_ids) | {d[field] for d in donors.values() for field in ("gemma_wrong_key", "shuffled_key")}
                        | {r["item_id"] for r in noops})
    ministral_keys = sorted(set(all_ids) | {r["item_id"] for r in noops})
    return {"primary": primary, "secondary": secondary, "map_noop": noops,
            "required_state_keys": {"gemma": gemma_keys, "ministral": ministral_keys},
            "exclusions": exclusions,
            "counts": {"primary_prompts": len(primary), "primary_questions": len({r["question_id"] for r in primary}),
                       "secondary_prompts": len(secondary), "secondary_questions": len({r["question_id"] for r in secondary}),
                       "map_noop_prompts": len(noops), "map_noop_questions": len({r["question_id"] for r in noops}),
                       "gemma_wrong_same_question": sum(d["gemma_wrong_kind"] == "same_question" for d in donors.values()),
                       "gemma_wrong_fallback": sum(d["gemma_wrong_kind"] != "same_question" for d in donors.values()),
                       "required_gemma_states": len(gemma_keys), "required_ministral_states": len(ministral_keys),
                       "exclusion_reasons": dict(sorted(Counter(f"{e['scope']}: {e['reason']}" for e in exclusions).items()))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "Numerical")
    args = parser.parse_args()
    root = args.root.resolve()
    q, prompts, g, m, tokens, source_changes = validate_sources(root)
    flags = read_json(root / "data/quality_flags.json")
    review = read_json(root / "data/team_review_exclusions.json")["exclusions"]
    require(len(review) == 120 and set(review) <= set(q), "Unexpected review exclusions")
    require(any(r["question_id"] == "sfq_13685" for r in flags["scoring_sensitivity"]), "Missing Boyle flag")
    selected = select_items(q, prompts, g, m, tokens, flags, review)
    source_names = ["data/questions_2000.jsonl", "data/paraphrases_10000.jsonl", "data/quality_flags.json",
                    "data/team_review_exclusions.json", "Inputs/SOURCES.sha256", "Inputs/ministral/greedy_responses.jsonl",
                    "Inputs/ministral/experiment_settings.json", "Inputs/ministral/mechanistic_adjacent_question_means.csv",
                    "Runs/gemma_greedy/all/run_manifest.json", "Runs/gemma_greedy/all/responses.jsonl",
                    "Runs/gemma_greedy/all/summary.json", "Numerical/ministral_answer_tokens.json",
                    "Numerical/lima_prepared_v2/manifest.json", "Numerical/lima_prepared_v2/prompts.jsonl",
                    "Numerical/lima_length_audit/audit.json", "Datasets/lima/REVISION.txt", "Datasets/lima/SOURCES.sha256",
                    "Scripts/build_eval_set.py", "Scripts/check_preregistration.py", "Scripts/study_design.py", "Scripts/load_models.py", "Scripts/scoring.py",
                    "Scripts/gemma_greedy.py", "Scripts/prepare_lima.py", "Scripts/prepare_eval_tokens.py", "requirements.txt"]
    source_hashes = {name: sha(root / name) for name in source_names}
    selection = {"schema_version": 1, "seed": SEED, "source_sha256": source_hashes, **selected}
    selection_bytes = encoded(selection)
    design = {**protocol(), "evaluation_items_sha256": hashlib.sha256(selection_bytes).hexdigest(),
              "counts": selected["counts"], "source_sha256": source_hashes,
              "documented_source_snapshot_changes": source_changes,
              "freeze_status": "Pre-collection protocol; effective only when this design and bound eval/LIMA files are committed",
              "activation_data_collected_at_registration": False}
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["item_id", "question", "canonical_answer", "gemma_correct_answer", "ministral_wrong_answer",
                     "correct_token_id", "wrong_token_id", "correct_key", "gemma_wrong_key", "gemma_wrong_kind", "shuffled_key"])
    for row in selected["primary"]:
        writer.writerow([row[field] for field in ("item_id", "question", "canonical_answer", "gemma_correct_answer",
                         "ministral_wrong_answer", "correct_token_id", "wrong_token_id", "correct_key", "gemma_wrong_key",
                         "gemma_wrong_kind", "shuffled_key")])
    outputs = {"eval_items.json": selection_bytes, "design.json": encoded(design),
               "eval_primary_review.csv": buffer.getvalue().encode("utf-8")}
    # Check all outputs before writing any; preserve previous registrations.
    for name, content in outputs.items():
        path = args.out / name
        require(not path.exists() or path.read_bytes() == content, f"{path} differs; use a fresh --out or explicit protocol amendment")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = args.out / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
    print(json.dumps(selected["counts"], indent=2))
    print(f"Saved design and eval items: {args.out}")
    print("Commit design/eval/LIMA provenance before collecting any activation dataset.")


if __name__ == "__main__":
    main()
