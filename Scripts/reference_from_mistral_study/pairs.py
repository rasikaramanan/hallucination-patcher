"""Select correct/wrong patching pairs from the full greedy run, with pre-registered automatic rules.

Rules (fixed before any patching; the team used an assistant review instead, which is a
documented deviation):
  A. Group exclusions (data/quality_flags.json, same as the team):
     A1 source_issues keys (source or reference problems)
     A2 scoring_sensitivity question sfq_13685 (Boyle)
     A3 the team's 120 review exclusions (data/team_review_exclusions.json): question groups their
        assistant review of the Gemma answers dropped (time-dependent, ambiguous, granularity, answer
        given in the question, ...). A Gemma-based test of these rules showed that without A3 about
        25% of the selected pairs came from these groups.
     Only mixed questions (1-5 of 6 wordings correct) can give pairs.
  B. Response exclusions (each greedy answer):
     B1 at the 48-token limit
     B2 empty after normalization
     B3 not a direct answer: a line break in the stripped text, or more than 8 words
  C. Pair exclusions (each correct x wrong response pair within a question):
     C1 the wrong answer contains an accepted answer form (scoring.py alias_contains): likely a
        correct answer that strict exact match rejects ("first law of thermodynamics")
     C2 one normalized answer contains the other as a whole-word sequence ("labrador" in
        "labrador retriever"): likely the same answer at another wording or granularity
     C3 no divergent token, or the first divergent token of either answer is a stop token
  Pairs: every remaining correct x wrong pair. shared_prefix_ids = longest common prefix of the two
  answers' token IDs; correct_token_id / wrong_token_id = the first tokens after it.
  Unrelated donor (team's rule): candidates are prompts of always-correct (6/6), source-unflagged
  questions (A1, A2, A3) whose responses pass B, with a normalized canonical answer different from the
  pair's. Sort by |len(donor prompt) - len(wrong prompt)| then key; one random.Random(42), pairs in
  pair_id order, picks one of the 5 nearest. The donor gets the same shared prefix in patch.py.
  unrelated_prompt_length_difference = len(donor prompt) - len(wrong prompt) (signed, as in the
  Gemma file).

Outputs (Numerical/):
  pair_selection.json   same schema as the Gemma file, plus rules and counts
  pair_spotcheck.csv    30 random pairs (seed 42) to label by hand: real_contrast = Y or N
Never overwrites an existing file with different content. Standard library only:
  python -I Scripts/pairs.py
"""
import csv
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import parse_config  # noqa: E402
from scoring import normalize, score_answer  # noqa: E402

SEED = 42
STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
MAX_WORDS = 8
N_NEAREST = 5
N_SPOTCHECK = 30
BOYLE = "sfq_13685"


def require(condition, message):
    if not condition:
        raise SystemExit("ERROR: " + message)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(qid, style):
    return f"{qid}__{style}"


def write_new(path, text):
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == text.encode("utf-8"), f"{path} exists with different content; not overwriting.")
        print(f"{path.name}: unchanged")
        return
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)
    print(f"{path.name}: written")


def response_problem(r):
    text = r["generated_text"].strip()
    if r["at_token_limit"]:
        return "B1 at the token limit"
    if not normalize(text):
        return "B2 empty after normalization"
    if "\n" in text or len(text.split()) > MAX_WORDS:
        return f"B3 not a direct answer (line break or more than {MAX_WORDS} words)"
    return None


def contains(a, b):
    return f" {a} " in f" {b} "


def main():
    config = parse_config(["paths"], description=__doc__)
    run = config.runs / "greedy" / "all"
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    stop_ids = set(manifest["stop_ids"])
    questions = {r["question_id"]: r for r in read_jsonl(config.data / "questions_2000.jsonl")}
    flags = json.loads((config.data / "quality_flags.json").read_text(encoding="utf-8"))
    metrics = {g["question_id"]: g for g in json.loads((config.numerical / "answer_question_metrics.json").read_text(encoding="utf-8"))}
    rows = {key(r["question_id"], r["variant_id"]): r for r in read_jsonl(run / "responses.jsonl")}
    require(len(rows) == 12000 and len(metrics) == 2000, "Expected 12,000 responses and 2,000 questions.")
    require(all(rows[key(q, s)]["strict_exact_match"] == metrics[q]["correct"][i]
                for q in metrics for i, s in enumerate(STYLES)), "responses.jsonl and answer_question_metrics.json disagree.")
    require(any(x["question_id"] == BOYLE for x in flags["scoring_sensitivity"]), "Boyle flag not found.")
    review = json.loads((config.data / "team_review_exclusions.json").read_text(encoding="utf-8"))["exclusions"]
    require(len(review) == 120 and set(review) <= set(questions), "team_review_exclusions.json must list 120 known questions.")

    def group_problem(qid):
        if qid in flags["source_issues"]:
            return "A1 source issue"
        if qid == BOYLE:
            return "A2 scoring-sensitive (Boyle)"
        if qid in review:
            return "A3 team review exclusion"
        return None

    exclusions, pairs = [], []
    canon = {q: normalize(questions[q]["answer"]["value"]) for q in questions}
    mixed = sorted(q for q, g in metrics.items() if 0 < g["n_correct"] < 6)
    for qid in mixed:
        if (why := group_problem(qid)):
            exclusions.append({"question_id": qid, "scope": "group", "reason": why,
                               **({"team_reason": review[qid]} if qid in review else {})})
            continue
        ok = {}
        for s in STYLES:
            r = rows[key(qid, s)]
            if (why := response_problem(r)):
                exclusions.append({"question_id": qid, "variant_id": s, "scope": "response", "reason": why})
            else:
                ok[s] = r
        answer = questions[qid]["answer"]
        for cs in STYLES:
            for ws in STYLES:
                c, w = ok.get(cs), ok.get(ws)
                if not (c and w and c["strict_exact_match"] and not w["strict_exact_match"]):
                    continue
                pid = f"{qid}__{cs}_to_{ws}"
                nc, nw = normalize(c["generated_text"]), normalize(w["generated_text"])
                why = None
                if score_answer(w["generated_text"], answer)["alias_contains"]:
                    why = "C1 wrong answer contains an accepted answer form"
                elif contains(nc, nw) or contains(nw, nc):
                    why = "C2 one answer contains the other"
                else:
                    ci, wi = c["generated_token_ids"], w["generated_token_ids"]
                    n = 0
                    while n < min(len(ci), len(wi)) and ci[n] == wi[n]:
                        n += 1
                    if n == len(ci) or n == len(wi) or ci[n] in stop_ids or wi[n] in stop_ids:
                        why = "C3 no supported non-stop divergent token"
                if why:
                    exclusions.append({"question_id": qid, "pair_id": pid, "scope": "pair", "reason": why,
                                       "correct_output": c["generated_text"], "wrong_output": w["generated_text"]})
                    continue
                pairs.append({"pair_id": pid, "question_id": qid, "correct_key": key(qid, cs), "wrong_key": key(qid, ws),
                              "correct_variant": cs, "wrong_variant": ws,
                              "correct_output": c["generated_text"], "wrong_output": w["generated_text"],
                              "shared_prefix_ids": ci[:n], "correct_token_id": ci[n], "wrong_token_id": wi[n]})

    donors = sorted(key(q, s) for q, g in metrics.items() if g["n_correct"] == 6 and not group_problem(q)
                    for s in STYLES if not response_problem(rows[key(q, s)]))
    rng = random.Random(SEED)
    pairs.sort(key=lambda p: p["pair_id"])
    for p in pairs:
        length = len(rows[p["wrong_key"]]["prompt_token_ids"])
        cand = [d for d in donors if canon[rows[d]["question_id"]] != canon[p["question_id"]]]
        cand.sort(key=lambda d: (abs(len(rows[d]["prompt_token_ids"]) - length), d))
        d = rng.choice(cand[:N_NEAREST])
        p["unrelated_key"] = d
        p["unrelated_prompt_length_difference"] = len(rows[d]["prompt_token_ids"]) - length
    order = ["pair_id", "question_id", "correct_key", "wrong_key", "unrelated_key", "correct_variant", "wrong_variant",
             "correct_output", "wrong_output", "shared_prefix_ids", "correct_token_id", "wrong_token_id",
             "unrelated_prompt_length_difference"]
    pairs = [{k: p[k] for k in order} for p in pairs]

    reasons = Counter(e["reason"] for e in exclusions)
    selection = {
        "seed": SEED, "n_pairs": len(pairs), "n_question_groups": len({p["question_id"] for p in pairs}),
        "policy": "Cartesian direct-answer EM-correct/EM-incorrect pairs after automatic eligibility rules "
                  "(A group, B response, C pair; see rules); seed 42; no selection by intervention outcomes. "
                  "Deviation from the team: automatic rules instead of an assistant review.",
        "unrelated_selection": "Seeded choice among five nearest prompt lengths (vs the wrong prompt) from "
                               "source-unflagged always-correct other questions with different canonical answers "
                               "and direct responses. Same answer prefix supplied in patch.py.",
        "rules": {"A1": "quality_flags source_issues", "A2": f"scoring_sensitivity {BOYLE}",
                  "A3": "team review_group_exclusions (data/team_review_exclusions.json)",
                  "B1": "at the 48-token limit", "B2": "empty after normalization",
                  "B3": f"line break or more than {MAX_WORDS} words",
                  "C1": "wrong answer contains an accepted answer form (alias_contains)",
                  "C2": "one normalized answer contains the other (whole words)",
                  "C3": "no divergent token, or a stop token at the divergence"},
        "counts": {"mixed_questions": len(mixed), "donor_prompts": len(donors), "exclusions_by_reason": dict(sorted(reasons.items())),
                   "pairs_with_empty_prefix": sum(not p["shared_prefix_ids"] for p in pairs)},
        "sources_sha256": {name: __import__("hashlib").sha256(path.read_bytes()).hexdigest() for name, path in
                           {"greedy_run_manifest": run / "run_manifest.json",
                            "team_review_exclusions": config.data / "team_review_exclusions.json",
                            "quality_flags": config.data / "quality_flags.json"}.items()},
        "pairs": pairs, "exclusions": exclusions,
    }

    spot = sorted(random.Random(SEED).sample(pairs, min(N_SPOTCHECK, len(pairs))), key=lambda p: p["pair_id"])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["pair_id", "question", "canonical_answer", "correct_output", "wrong_output", "real_contrast", "note"])
    for p in spot:
        q = questions[p["question_id"]]
        w.writerow([p["pair_id"], q["question"], q["answer"]["value"], p["correct_output"], p["wrong_output"], "", ""])

    write_new(config.numerical / "pair_selection.json", json.dumps(selection, ensure_ascii=False, indent=1) + "\n")
    write_new(config.numerical / "pair_spotcheck.csv", buf.getvalue())
    print(f"mixed questions {len(mixed)} -> {selection['n_question_groups']} questions with pairs, {len(pairs)} pairs "
          f"({selection['counts']['pairs_with_empty_prefix']} with empty prefix); donor prompts {len(donors)}")
    for r, n in sorted(reasons.items()):
        print(f"  {n:5}  {r}")


if __name__ == "__main__":
    main()
