"""Tokenize Gemma-correct answers with the pinned Ministral tokenizer (no model weights).

This supplies the secondary evaluation set's target token IDs without importing a tokenizer
inside the stdlib-only evaluation builder. With an existing cache:
    python -I Scripts/prepare_eval_tokens.py
On a fresh pod (downloads tokenizer files only, never weights):
    python -I Scripts/prepare_eval_tokens.py --download-tokenizer
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Runs/gemma_greedy/all")
    parser.add_argument("--out", type=Path, default=ROOT / "Numerical/ministral_answer_tokens.json")
    parser.add_argument("--download-tokenizer", action="store_true",
                        help="Allow downloading only pinned tokenizer/config files on a fresh pod")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from load_models import MINISTRAL, check_versions, require
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    require(not args.out.exists(), f"Output exists; choose a fresh --out: {args.out}")
    check_versions()
    manifest = json.loads((args.run / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    require(summary["complete"] and summary["n_prompts"] == 12000 and not summary["pilot"],
            "Need the completed full Gemma run")
    binding = sha(args.run / "run_manifest.json")
    with (args.run / "responses.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require(len(rows) == 12000 and all(row["manifest_sha256"] == binding for row in rows),
            "Gemma run records do not match its manifest")
    require(manifest["device"] == "NVIDIA RTX 4000 Ada Generation", "Unexpected Gemma run device")
    path = snapshot_download(MINISTRAL.model_id, revision=MINISTRAL.revision,
                             local_files_only=not args.download_tokenizer,
                             allow_patterns=["config.json", "tokenizer*", "special_tokens_map.json",
                                             "added_tokens.json", "chat_template*", "*.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                             **MINISTRAL.tokenizer_kwargs)
    template_hash = hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest()
    require(template_hash == MINISTRAL.chat_template_sha256, "Ministral template mismatch")
    for text in MINISTRAL.single_tokens:
        require(len(tokenizer.encode(text, add_special_tokens=False)) == 1, "Ministral regex check failed")
    items = {}
    for row in rows:
        if not row["strict_exact_match"]:
            continue
        key = row["question_id"] + "__" + row["variant_id"]
        require(key not in items, f"Duplicate prompt: {key}")
        text = row["generated_text"]
        items[key] = {"text": text, "token_ids": tokenizer.encode(text, add_special_tokens=False)}
    output = {"purpose": "Ministral tokenization of Gemma-correct answer text for secondary targets",
              "model_id": MINISTRAL.model_id, "revision": MINISTRAL.revision,
              "tokenizer_kwargs": MINISTRAL.tokenizer_kwargs, "chat_template_sha256": template_hash,
              "add_special_tokens": False, "strip_text": False,
              "source_hashes": {name: sha(args.run / name)
                                for name in ("run_manifest.json", "responses.jsonl", "summary.json")},
              "code_sha256": {name: sha(Path(__file__).parent / name)
                              for name in ("prepare_eval_tokens.py", "load_models.py")},
              "versions": {name: importlib.metadata.version(name)
                           for name in ("transformers", "tokenizers", "huggingface-hub")},
              "items": items}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"Tokenized {len(items)} Gemma-correct answers with Ministral's tokenizer.")
    print(f"Saved: {args.out}")
    print("No model weights loaded, no activations collected.")


if __name__ == "__main__":
    main()
