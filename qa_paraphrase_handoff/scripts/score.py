"""Separate exact matching from response-bound reviewed correctness."""
import argparse
from collections import defaultdict
from pathlib import Path
from common import (ROOT, frozen_inputs, identity, key, output_dir, read_json, read_jsonl,
                    require, responses, score_answer, sha, write_json, write_jsonl)


def annotation_matches(annotation, row):
    return (annotation.get("response_sha256") == identity(row)
            and annotation.get("generated_text") == row["generated_text"]
            and annotation.get("generated_token_ids") == row["generated_token_ids"])


def score_rows(rows, annotations, questions):
    judged, pending = [], []
    prompt_text = {key(r): r["question"] for r in read_jsonl(ROOT / "data/evaluation_prompts_600.jsonl")}
    for row in rows:
        a = annotations.get(key(row))
        matches = a is not None and annotation_matches(a, row)
        valid = matches and isinstance(a.get("correct"), bool)
        if valid:
            require(a.get("direct_answer") is None or isinstance(a["direct_answer"], bool), f"direct_answer must be a boolean or null for {key(row)}.")
            require(bool(a.get("reason", "").strip()), f"Supply a scoring reason for {key(row)}.")
        judged.append({**row, **score_answer(row["generated_text"], questions[row["question_id"]]["answer"]),
                       "reviewed_correct": a["correct"] if valid else None,
                       "review_reason": a["reason"] if valid else "Changed or new response requires review.",
                       "direct_answer": a.get("direct_answer") if valid else None,
                       "candidate_surface": a.get("candidate_surface") if valid else None})
        if not valid:
            pending.append({**{k: row[k] for k in ["question_id", "variant_id", "generated_text", "generated_token_ids", "response_sha256"]},
                            "question": prompt_text[key(row)],
                            "canonical_answer": questions[row["question_id"]]["answer"]["value"],
                            "correct": None, "direct_answer": None, "candidate_surface": None, "reason": ""})
    # A formerly uniform group can become mixed after a changed response.
    # Published correctness of unchanged responses does not establish their
    # direct-answer eligibility for this new causal comparison.
    pending_keys = {key(r) for r in pending}
    for group in group_rows(judged):
        if group["outcome"] != "mixed":
            continue
        for row in judged:
            if row["question_id"] == group["question_id"] and row["direct_answer"] is None and key(row) not in pending_keys:
                pending.append({**{k: row[k] for k in ["question_id", "variant_id", "generated_text", "generated_token_ids", "response_sha256"]},
                                "question": prompt_text[key(row)],
                                "canonical_answer": questions[row["question_id"]]["answer"]["value"],
                                "correct": row["reviewed_correct"], "direct_answer": None,
                                "candidate_surface": row.get("candidate_surface"), "reason": row["review_reason"],
                                "review_needed": "Direct-answer eligibility for a newly mixed question; keep or revise the existing correctness judgment."})
    return judged, pending


def group_rows(rows):
    issues = read_json(ROOT / "data/quality_flags.json")["source_issues"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)
    result = []
    for qid, part in sorted(groups.items()):
        known = all(r["reviewed_correct"] is not None for r in part)
        correct = sum(r["reviewed_correct"] is True for r in part)
        result.append({"question_id": qid, "n_variants": len(part), "correct_of_6": correct if known else None,
                       "strict_exact_of_6": sum(r["strict_exact_match"] for r in part),
                       "outcome": ("always_correct" if correct == len(part) else "always_incorrect" if correct == 0 else "mixed") if known else "needs_review",
                       "source_flagged": qid in issues, "source_issues": issues.get(qid, [])})
    return result


def reviewed_run(run):
    run = Path(run)
    rows = responses(run)
    scores = read_jsonl(run / "scored_responses.jsonl")
    require([(key(r), identity(r)) for r in rows] == [(key(r), identity(r)) for r in scores], "Scoring does not match these responses.")
    require(all(isinstance(r.get("reviewed_correct"), bool) for r in scores), "Complete review_required.jsonl and rerun score.py first.")
    provenance = read_json(run / "score_manifest.json")
    require(provenance["scoring_code_sha256"] == sha(Path(__file__)), "Scoring implementation changed; rerun score.py.")
    require(provenance["responses_sha256"] == sha(run / "responses.jsonl"), "Responses changed since scoring.")
    require(provenance["scored_sha256"] == sha(run / "scored_responses.jsonl"), "Scoring changed; rerun score.py.")
    groups = group_rows(scores)
    mixed = {g["question_id"] for g in groups if g["outcome"] == "mixed"}
    require(all(isinstance(r.get("direct_answer"), bool) for r in scores if r["question_id"] in mixed),
            "Annotate direct-answer eligibility for newly mixed groups and rerun score.py.")
    return scores, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--review", help="Edited JSONL judgments for changed responses; exact response identity is required.")
    args = p.parse_args()
    run = output_dir(args.run)
    questions, _ = frozen_inputs()
    rows = responses(run)
    annotations = {key(r): r for r in read_jsonl(ROOT / "annotations/correctness.jsonl")}
    saved_decisions = run / "review_decisions.jsonl"
    if saved_decisions.exists():
        annotations.update({key(r): r for r in read_jsonl(saved_decisions)})
    if args.review:
        supplied = read_jsonl(args.review)
        require(len({key(r) for r in supplied}) == len(supplied), "Duplicate review decisions.")
        for a in supplied:
            require(key(a) in {key(r) for r in rows}, "Review contains a response outside this run.")
            annotations[key(a)] = a
    judged, pending = score_rows(rows, annotations, questions)
    actual = {key(r): r for r in rows}
    write_jsonl(saved_decisions, [a for k, a in sorted(annotations.items()) if k in actual
                and annotation_matches(a, actual[k]) and isinstance(a.get("correct"), bool)])
    write_jsonl(run / "scored_responses.jsonl", judged)
    write_json(run / "question_groups.json", group_rows(judged))
    # Preserve edited review files across multiple rounds of annotations.
    queue = run / ("remaining_review.jsonl" if args.review else "review_required.jsonl")
    stem, index = queue.stem, 2
    while queue.exists():
        queue = run / f"{stem}_{index}.jsonl"
        index += 1
    write_jsonl(queue, pending)
    write_json(run / "score_manifest.json", {"responses_sha256": sha(run / "responses.jsonl"),
               "scoring_code_sha256": sha(Path(__file__)), "review_decisions_sha256": sha(saved_decisions),
               "reference_annotations_sha256": sha(ROOT / "annotations/correctness.jsonl"),
               "review_sha256": sha(args.review) if args.review else None,
               "scored_sha256": sha(run / "scored_responses.jsonl")})
    print(f"Strict exact: {sum(r['strict_exact_match'] for r in judged)}/{len(rows)}; reviewed decisions: {len(rows)-len(pending)}/{len(rows)}")
    if pending:
        print(f"Review {queue}; fill correct, direct_answer, and reason. Preserve response identity fields.")


if __name__ == "__main__":
    main()
