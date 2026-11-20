"""Verify a committed, unchanged pre-registration before activation collection (CPU only)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_eval_set import validate_sources, select_items, read_json, require  # noqa: E402
from study_design import protocol  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    design = read_json(root / "Numerical/design.json")
    selection = read_json(root / "Numerical/eval_items.json")
    require(hashlib.sha256((root / "Numerical/eval_items.json").read_bytes()).hexdigest()
            == design["evaluation_items_sha256"], "Evaluation items differ from registered digest")
    require(selection["source_sha256"] == design["source_sha256"], "Source bindings differ")
    for name, digest in design["source_sha256"].items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, f"Registered file changed: {name}")
    for field, value in protocol().items():
        require(design[field] == value, f"Protocol differs: {field}")
    q, prompts, g, m, tokens, changes = validate_sources(root)
    flags = read_json(root / "data/quality_flags.json")
    review = read_json(root / "data/team_review_exclusions.json")["exclusions"]
    reproduced = select_items(q, prompts, g, m, tokens, flags, review)
    for field, value in reproduced.items():
        require(selection[field] == value, f"Selection does not reproduce: {field}")
    require(design["documented_source_snapshot_changes"] == changes, "Source deviations differ")
    result = subprocess.run(["git", "log", "-1", "--format=%H", "--", "Numerical/design.json"],
                            cwd=root, capture_output=True, text=True)
    commit = result.stdout.strip()
    require(result.returncode == 0 and len(commit) == 40,
            "No committed pre-registration found; commit design/evaluation/LIMA files before collection")
    paths = list(design["source_sha256"]) + ["Numerical/design.json", "Numerical/eval_items.json",
                                           "PREREGISTRATION.md", ".gitattributes", ".gitignore"]
    listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=root,
                            capture_output=True, text=True, check=True)
    tracked = set(listed.stdout.splitlines())
    require(set(paths) <= tracked, "Registration commit is missing bound source files")
    unchanged = subprocess.run(["git", "diff", "--quiet", commit, "--", *paths], cwd=root)
    require(unchanged.returncode == 0, "Bound files differ from the pre-registration commit")
    print(json.dumps({"registration_commit": commit, "counts": selection["counts"]}, indent=2))
    print("OK: committed pre-registration and all bound inputs verified. No activations collected by this check.")


if __name__ == "__main__":
    main()
