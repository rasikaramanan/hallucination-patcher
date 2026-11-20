"""Audit LIMA prompt lengths with pinned tokenizers; no model weights or activations.

Run on the pod: python -I Scripts/audit_lima.py
Uses the existing study system instruction for this audit. Does not filter or split data.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_models import PROFILES, SYSTEM_PROMPT, check_versions  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVISION = "68958e98267f5fb4a52a03ebcdae4ae59213fa7c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(values):
    values = sorted(values)
    return {"count": len(values), "min": values[0],
            **{f"p{p}": values[math.ceil(len(values) * p / 100) - 1]
               for p in (50, 90, 95, 99)}, "max": values[-1],
            "above": {str(cap): sum(n > cap for n in values)
                      for cap in (1024, 2048, 4096, 8192)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Datasets/lima")
    parser.add_argument("--out", type=Path, default=ROOT / "Numerical/lima_length_audit")
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError(f"Output already exists; choose a fresh --out: {args.out}")
    check_versions()
    revision = (args.data / "REVISION.txt").read_text().strip()
    if revision != REVISION:
        raise RuntimeError(f"Unexpected LIMA revision: {revision}")
    # Verify the download-time hashes before reading the records.
    for line in (args.data / "SOURCES.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in {"train.jsonl", "test.jsonl", "README.md"}:
            raise RuntimeError(f"Unexpected checksum entry: {name}")
        if sha(args.data / name) != digest:
            raise RuntimeError(f"Checksum mismatch: {name}")
    rows = []
    for split, expected in (("train", 1030), ("test", 300)):
        records = [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if len(records) != expected:
            raise RuntimeError(f"Unexpected {split} record count: {len(records)}")
        for index, record in enumerate(records):
            turns = record.get("conversations")
            if not isinstance(turns, list) or not turns or not isinstance(turns[0], str) or not turns[0].strip():
                raise RuntimeError(f"Invalid first prompt: {split}:{index}")
            rows.append({"id": f"{split}:{index}", "split": split, "prompt": turns[0],
                         "prompt_sha256": hashlib.sha256(turns[0].encode()).hexdigest(),
                         "lengths": {}})
    tokenizers = {}
    for name, profile in PROFILES.items():
        print(f"Loading {name} tokenizer only...", flush=True)
        path = snapshot_download(profile.model_id, revision=profile.revision,
                                 allow_patterns=["config.json", "tokenizer*", "special_tokens_map.json",
                                                 "added_tokens.json", "chat_template*", "*.jinja"])
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                 **profile.tokenizer_kwargs)
        template_hash = hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest()
        if template_hash != profile.chat_template_sha256:
            raise RuntimeError(f"{name}: chat template differs from the profile")
        for token in profile.single_tokens:
            if len(tokenizer.encode(token, add_special_tokens=False)) != 1:
                raise RuntimeError(f"{name}: tokenizer check failed for {token!r}")
        tokenizers[name] = {"model_id": profile.model_id, "revision": profile.revision,
                            "chat_template_sha256": template_hash, "kwargs": profile.tokenizer_kwargs}
        for row in rows:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": row["prompt"]}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            row["lengths"][name] = len(tokenizer.encode(text, add_special_tokens=False))
    summary = {}
    for split in ("train", "test"):
        subset = [row for row in rows if row["split"] == split]
        summary[split] = {name: summarize([row["lengths"][name] for row in subset])
                          for name in PROFILES}
        summary[split]["either_model"] = summarize([max(row["lengths"].values()) for row in subset])
    result = {"dataset": "GAIR/lima", "revision": revision, "system_prompt": SYSTEM_PROMPT,
              "prompt_extraction": "conversations[0], unchanged; no truncation or filtering",
              "tokenizers": tokenizers, "summary": summary,
              "input_hashes": {name: sha(args.data / name)
                               for name in ("train.jsonl", "test.jsonl", "README.md", "SOURCES.sha256")},
              "code_hashes": {name: sha(Path(__file__).parent / name)
                              for name in ("audit_lima.py", "load_models.py")},
              "versions": {name: importlib.metadata.version(name)
                           for name in ("torch", "transformers", "huggingface-hub", "tokenizers")},
              "items": [{k: v for k, v in row.items() if k != "prompt"} for row in rows]}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.out / 'audit.json'}")


if __name__ == "__main__":
    main()
