"""Prepare the agreed LIMA split and provenance. Standard library only; no activations.

Run: python -I Scripts/prepare_lima.py
This is LIMA preparation, not the full experiment pre-registration.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
REVISION = "68958e98267f5fb4a52a03ebcdae4ae59213fa7c"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized(text):
    # Conservative textual screen, not a guarantee of semantic disjointness.
    return " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", text).casefold()).split())


def apply_approved_exclusion(items):
    """Drop only the user-approved training duplicate; never reshuffle other assignments."""
    by_id = {row["id"]: row for row in items}
    removed, kept = by_id["train:547"], by_id["test:83"]
    expected = normalized("I'm feeling a bit lonely these days, how can I make new friends?")
    require(removed["split"] == "train" and kept["split"] == "test",
            "Approved duplicate is not in the expected splits")
    require(normalized(removed["prompt"]) == normalized(kept["prompt"]) == expected,
            "Approved duplicate prompt differs from the reviewed text")
    exclusions = [{"id": removed["id"], "original_split": "train", "retained_duplicate": kept["id"],
                   "prompt_sha256": removed["prompt_sha256"],
                   "reason": "User-approved exclusion of training duplicate of official test prompt; no reshuffle"}]
    return [row for row in items if row["id"] != removed["id"]], exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Datasets/lima")
    parser.add_argument("--audit", type=Path, default=ROOT / "Numerical/lima_length_audit/audit.json")
    parser.add_argument("--trivia-data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "Numerical/lima_prepared_v2")
    args = parser.parse_args()
    require(not args.out.exists(), f"Output exists; choose a fresh --out: {args.out}")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    require(audit["revision"] == REVISION == (args.data / "REVISION.txt").read_text().strip(),
            "Unexpected dataset revision")
    for name in ("train.jsonl", "test.jsonl", "README.md", "SOURCES.sha256"):
        require(sha(args.data / name) == audit["input_hashes"][name], f"Input differs from audit: {name}")
    # Ensure the audited instruction is still the loader's instruction, without importing torch.
    loader = Path(__file__).parent / "load_models.py"
    assignments = {node.targets[0].id: ast.literal_eval(node.value)
                   for node in ast.parse(loader.read_text(encoding="utf-8")).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in {"SYSTEM_PROMPT", "MAX_PROMPT_TOKENS", "LIMA_MAX_PROMPT_TOKENS"}}
    require(audit["system_prompt"] == assignments["SYSTEM_PROMPT"], "System instruction changed since audit")
    require(assignments["MAX_PROMPT_TOKENS"] == 1024 and assignments["LIMA_MAX_PROMPT_TOKENS"] == 2048,
            "Loader caps differ from the agreed caps")
    audited = {row["id"]: row for row in audit["items"]}
    require(len(audited) == len(audit["items"]) == 1330, "Audit has missing or duplicate IDs")
    indices = list(range(1030))
    random.Random(42).shuffle(indices)
    validation = set(indices[:103])
    items = []
    for source, expected in (("train", 1030), ("test", 300)):
        records = read_jsonl(args.data / f"{source}.jsonl")
        require(len(records) == expected, f"Unexpected {source} size")
        for index, record in enumerate(records):
            key = f"{source}:{index}"
            prompt = record["conversations"][0]
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            checked = audited[key]
            require(checked["split"] == source and checked["prompt_sha256"] == digest,
                    f"Prompt differs from audit: {key}")
            require(set(checked["lengths"]) == {"gemma", "ministral"}, f"Missing tokenizer lengths: {key}")
            require(all(1 < n <= 2048 for n in checked["lengths"].values()), f"Length outside protocol: {key}")
            split = "test" if source == "test" else ("validation" if index in validation else "train")
            items.append({"id": key, "split": split, "prompt": prompt,
                          "prompt_sha256": digest, "lengths": checked["lengths"]})
    items, exclusions = apply_approved_exclusion(items)
    groups = defaultdict(list)
    for row in items:
        groups[normalized(row["prompt"])].append(row["id"])
    duplicates = [ids for ids in groups.values() if len(ids) > 1]
    trivia = defaultdict(list)
    trivia_hashes = {}
    for name in ("questions_2000.jsonl", "paraphrases_10000.jsonl"):
        path = args.trivia_data / name
        trivia_hashes[name] = sha(path)
        for row in read_jsonl(path):
            trivia[normalized(row["question"])].append(
                {"question_id": row["question_id"], "variant_id": row.get("variant_id", "original")})
    overlaps = [{"lima_id": row["id"], "triviaqa": trivia[normalized(row["prompt"]) ]}
                for row in items if normalized(row["prompt"]) in trivia]
    splits = {split: [row["id"] for row in items if row["split"] == split]
              for split in ("train", "validation", "test")}
    manifest = {"dataset": "GAIR/lima", "revision": REVISION, "seed": 42,
                "split_method": "Random(42).shuffle(range(1030)); first 103 validation; remainder training; official test held out; then exclude train:547 without reshuffling",
                "splits": splits, "counts": {k: len(v) for k, v in splits.items()},
                "counts_before_exclusions": {"train": 927, "validation": 103, "test": 300},
                "exclusions": exclusions,
                "system_prompt": audit["system_prompt"], "prompt_extraction": "conversations[0], unchanged",
                "lima_token_cap": 2048, "triviaqa_token_cap": 1024, "truncate": False,
                "tokenizers": audit["tokenizers"], "input_hashes": audit["input_hashes"],
                "audit_sha256": sha(args.audit), "triviaqa_hashes": trivia_hashes,
                "code_hashes": {"prepare_lima.py": sha(Path(__file__)), "load_models.py": sha(loader)},
                "normalized_duplicate_groups": duplicates, "normalized_triviaqa_overlaps": overlaps,
                "overlap_screen": "NFKC, casefold, punctuation to spaces, collapse whitespace; exact text only",
                "requires_review": bool(duplicates or overlaps),
                "registration_status": "LIMA preparation only; full experiment design and eval items must be committed before states"}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (args.out / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"counts": manifest["counts"], "excluded_records": len(exclusions), "duplicate_groups": len(duplicates),
                      "triviaqa_overlap_prompts": len(overlaps), "requires_review": manifest["requires_review"]}, indent=2))
    print(f"Saved: {args.out}")
    print("No activations collected. Commit the full pre-registration before collection.")


if __name__ == "__main__":
    main()
