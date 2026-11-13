"""Fixed tuning/test split of the patched Ministral questions, plus the test-only question sets.

Pool: the 425 questions that have correct/wrong patching pairs in the Ministral
selection (Numerical/pair_selection.json, from pairs.py). Same method as the Gemma study. Only these can give a causal or a
lens-rise layer, so only these are split. Every layer and bucket choice uses
the tuning half; results are reported on the test half.

Method: stratified by difficulty (how many of the 6 wordings the reference
greedy run got right, 1..5). Within each stratum, sorted IDs are shuffled with
random.Random(42) and dealt alternately to tuning and test, with one counter
running across strata so the halves differ by at most one question overall.
All 6 wordings and all pairs of a question stay on the same side.

Test-only sets (never used for any choice):
  mixed_unpatched  mixed questions without patching pairs (excluded upstream)
  always_correct   all 6 wordings right: harm check
  always_wrong     all 6 wordings wrong; always_wrong_sample_300 is a seeded subset

Writes Numerical/split.json. Rerunning reproduces it exactly; if a different
split.json already exists the script refuses to overwrite it. Standard library only.
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import parse_config  # noqa: E402

SEED = 42
STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
# Fingerprint of the Ministral greedy run and pair selection, so files from another model are rejected.
# (Gemma study: gemma-3-1b-it, pool 263, pairs 1,659, mixed 429, always correct 152, always wrong 1,419.)
EXPECTED = {"model_id": "mistralai/Ministral-3-3B-Instruct-2512-BF16", "n_questions": 2000, "n_pool": 425,
            "n_pairs": 2627, "n_mixed": 565, "n_always_correct": 403, "n_always_wrong": 1032}
ALWAYS_WRONG_SAMPLE = 300


def require(condition, message):
    if not condition:
        raise SystemExit("ERROR: " + message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(numerical):
    settings_path = numerical / "experiment_settings.json"
    metrics_path = numerical / "answer_question_metrics.json"
    pairs_path = numerical / "pair_selection.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    selection = json.loads(pairs_path.read_text(encoding="utf-8"))
    require(settings["model_id"] == EXPECTED["model_id"], f"experiment_settings.json is for {settings['model_id']}, not {EXPECTED['model_id']}.")

    n_correct = {g["question_id"]: g["n_correct"] for g in metrics}
    require(len(n_correct) == len(metrics) == EXPECTED["n_questions"], "answer_question_metrics.json must cover 2,000 unique questions.")
    require(all(len(g["correct"]) == len(STYLES) and sum(g["correct"]) == g["n_correct"] for g in metrics),
            "Per-wording labels disagree with n_correct.")

    pairs_per_question = Counter(p["question_id"] for p in selection["pairs"])
    pool = sorted(pairs_per_question)
    require(len(pool) == selection["n_question_groups"] == EXPECTED["n_pool"]
            and len(selection["pairs"]) == selection["n_pairs"] == EXPECTED["n_pairs"],
            "pair_selection.json does not match the frozen Ministral selection (425 questions, 2,627 pairs).")
    require(all(qid in n_correct and 0 < n_correct[qid] < 6 for qid in pool), "Every patched question must be mixed.")

    strata = defaultdict(list)
    for qid in pool:
        strata[n_correct[qid]].append(qid)
    rng = random.Random(SEED)
    sides = {"tuning": [], "test": []}
    per_stratum = {}
    turn = 0
    for k in sorted(strata):
        ids = sorted(strata[k])
        rng.shuffle(ids)
        counts = Counter()
        for qid in ids:
            side = "tuning" if turn % 2 == 0 else "test"
            sides[side].append(qid)
            counts[side] += 1
            turn += 1
        per_stratum[str(k)] = {"tuning": counts["tuning"], "test": counts["test"]}
    tuning, test = sorted(sides["tuning"]), sorted(sides["test"])
    require(not set(tuning) & set(test) and len(tuning) + len(test) == len(pool), "Split is not a partition of the pool.")

    mixed = sorted(q for q, n in n_correct.items() if 0 < n < 6)
    always_correct = sorted(q for q, n in n_correct.items() if n == 6)
    always_wrong = sorted(q for q, n in n_correct.items() if n == 0)
    require(len(mixed) == EXPECTED["n_mixed"] and len(always_correct) == EXPECTED["n_always_correct"]
            and len(always_wrong) == EXPECTED["n_always_wrong"], "Question-set sizes differ from the Ministral greedy run.")
    mixed_unpatched = sorted(set(mixed) - set(pool))
    always_wrong_sample = sorted(random.Random(SEED).sample(always_wrong, ALWAYS_WRONG_SAMPLE))

    return {
        "description": "Tuning/test split of the patched Ministral questions; all layer choices use tuning only.",
        "model_id": EXPECTED["model_id"],
        "seed": SEED,
        "method": "Stratified by reference n_correct (1-5 of 6 wordings). Within each stratum: sorted IDs, "
                  "random.Random(42).shuffle (one RNG, strata in ascending order), dealt alternately to tuning/test "
                  "with a counter shared across strata. Whole questions only: all wordings and pairs stay together.",
        "source_sha256": {p.name: sha256(p) for p in (settings_path, metrics_path, pairs_path)},
        "counts": {"pool": len(pool), "tuning": len(tuning), "test": len(test),
                   "tuning_pairs": sum(pairs_per_question[q] for q in tuning),
                   "test_pairs": sum(pairs_per_question[q] for q in test),
                   "tuning_prompts": 6 * len(tuning), "test_prompts": 6 * len(test),
                   "per_stratum": per_stratum,
                   "mixed_unpatched": len(mixed_unpatched), "always_correct": len(always_correct),
                   "always_wrong": len(always_wrong), "always_wrong_sample": len(always_wrong_sample)},
        "tuning": tuning,
        "test": test,
        "test_only": {"mixed_unpatched": mixed_unpatched, "always_correct": always_correct,
                      "always_wrong": always_wrong,
                      f"always_wrong_sample_{ALWAYS_WRONG_SAMPLE}": always_wrong_sample},
    }


def main():
    config = parse_config(["paths"], description=__doc__)
    split = build(config.numerical)
    text = json.dumps(split, indent=2) + "\n"
    out = config.split_file
    if out.exists():
        require(out.read_text(encoding="utf-8") == text,
                f"{out} exists and differs from a fresh build. The split is frozen; do not regenerate it. "
                "Move the old file away only if no result has used it yet.")
        print(f"{out} already exists and matches; nothing changed.")
    else:
        out.write_text(text, encoding="utf-8")
        print(f"Wrote {out}")
    c = split["counts"]
    print(f"pool {c['pool']}: tuning {c['tuning']} questions / {c['tuning_pairs']} pairs / {c['tuning_prompts']} prompts; "
          f"test {c['test']} questions / {c['test_pairs']} pairs / {c['test_prompts']} prompts")
    print("per stratum (n_correct: tuning/test):",
          ", ".join(f"{k}: {v['tuning']}/{v['test']}" for k, v in c["per_stratum"].items()))
    print(f"test-only: mixed_unpatched {c['mixed_unpatched']}, always_correct {c['always_correct']}, "
          f"always_wrong {c['always_wrong']} (sample {c['always_wrong_sample']})")


if __name__ == "__main__":
    main()
