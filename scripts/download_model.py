"""Download only the original pinned checkpoint and tokenizer."""
import argparse
from pathlib import Path
import shutil
from common import MODEL_ID, ROOT, require, sha, write_json
from model_profiles import PROFILES, model_profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--model-id", choices=list(PROFILES), default=MODEL_ID)
    p.add_argument("--cache-dir", help="Optional existing Hugging Face cache; read in offline mode when --offline is set.")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    profile = model_profile(args.model_id)
    out = Path(args.out).resolve()
    base = (ROOT / "models").resolve()
    require(out.is_relative_to(base) and out != base, "Download into a named directory under models/.")
    require(not out.exists() or not any(out.iterdir()), "Model destination must be empty.")
    from huggingface_hub import snapshot_download
    patterns = ["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json", "tokenizer*", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json", "*.jinja"]
    # Copy the pinned snapshot into the package's ignored model directory.
    # No conversion or quantization, and no library cache metadata in this copy.
    snapshot = Path(snapshot_download(args.model_id, revision=profile["revision"], allow_patterns=patterns,
                                     cache_dir=args.cache_dir, local_files_only=args.offline))
    out.mkdir(parents=True, exist_ok=True)
    for source in snapshot.iterdir():
        if source.is_file():
            shutil.copyfile(source, out / source.name)
    require(any(out.glob("*.safetensors")), "Checkpoint weights missing.")
    write_json(out / "download_manifest.json", {"model_id": args.model_id, "revision": profile["revision"],
               "artifact_sha256": {f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file()}})
    print(f"Pinned model saved to {out}")


if __name__ == "__main__":
    main()
