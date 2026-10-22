"""Shared file formats and the fixed experimental protocol (no model imports)."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import string
from model_profiles import model_profile, QWEN_ID

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TEMPLATE_HASH = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
SYSTEM = "Answer the trivia question with only the short answer. Do not explain."
STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
CONDITIONS = ["repair", "reverse", "noop_wrong", "noop_correct", "unrelated_wrong", "unrelated_correct"]
HIDDEN_SIZE = 1024
SELECTIVE_SETS = ["top_diff", "bottom_diff", "random"]
SELECTIVE_KS = [1, 8, 32, 128, 512, 1024]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    # str.splitlines also splits Unicode separators inside valid JSON strings.
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def output_dir(path):
    path = Path(path).resolve()
    base = (ROOT / "runs").resolve()
    require(path.is_relative_to(base) and path != base, "Write experiment outputs to a named directory under runs/.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def repo_relative(path):
    """Stable provenance paths, including externally mounted models/runs folders."""
    path = Path(path).resolve()
    for name in ("runs", "models"):
        base = (ROOT / name).resolve()
        if path.is_relative_to(base):
            return Path(name) / path.relative_to(base)
    return path.relative_to(ROOT)


def key(row):
    return row["question_id"] + "__" + row["variant_id"]


def identity(row):
    payload = {k: row[k] for k in ["generated_text", "generated_token_ids"]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def normalize(text):
    text = text.lower().replace("_", " ")
    text = "".join(c for c in text if c not in string.punctuation + "‘’´`")
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score_answer(text, answer):
    aliases = {normalize(s) for s in [answer["value"], *answer["aliases"], *answer["normalized_aliases"]]}
    aliases.discard("")
    normalized = normalize(text)
    clean = re.sub(r"^\s*(?:answer|the answer is)\s*[:：]?\s*", "", text, flags=re.I)
    hits = sorted(a for a in aliases if f" {a} " in f" {normalized} ")
    return {"strict_exact_match": normalized in aliases, "clean_exact_match": normalize(clean) in aliases,
            "alias_contains": bool(hits), "matched_aliases": hits}


def frozen_inputs():
    manifest = read_json(ROOT / "data/manifest.json")
    for name, digest in manifest["artifact_sha256"].items():
        require(sha(ROOT / "data" / name) == digest, f"Frozen input changed: {name}")
    questions = read_jsonl(ROOT / "data/questions_2000.jsonl")
    paraphrases = read_jsonl(ROOT / "data/paraphrases_10000.jsonl")
    evaluation = read_jsonl(ROOT / "data/evaluation_questions_100.jsonl")
    prompts = read_jsonl(ROOT / "data/evaluation_prompts_600.jsonl")
    ids = [q["question_id"] for q in questions]
    size = manifest["sample_size"]
    original_size = manifest.get("original_sample_size", size)
    require(len(ids) == len(set(ids)) == size, "Question count/uniqueness mismatch.")
    require(ids[:original_size] == sorted(ids[:original_size]) and ids[original_size:] == sorted(ids[original_size:]),
            "Expected original sorted sample followed by sorted additions.")
    require(len(paraphrases) == size * 5 and len({key(r) for r in paraphrases}) == size * 5,
            "Paraphrase count/uniqueness mismatch.")
    require([key(r) for r in paraphrases] == [qid + "__" + v for qid in ids for v in STYLES[1:]],
            "Paraphrase ID/style order mismatch.")
    selected = sorted(random.Random(manifest["evaluation_seed"]).sample(ids[:original_size], manifest["evaluation_size"]))
    require(selected == [q["question_id"] for q in evaluation] == manifest["evaluation_question_ids"], "Evaluation selection mismatch.")
    require([key(r) for r in prompts] == [qid + "__" + v for qid in selected for v in STYLES], "Prompt order mismatch.")
    return {q["question_id"]: q for q in questions}, prompts


def legacy_input_sha(name):
    """Hash the exact original input bytes used by the reference experiment."""
    prefix_rows = {"questions_500.jsonl": ("questions_2000.jsonl", 500),
                   "paraphrases_2500.jsonl": ("paraphrases_10000.jsonl", 2500)}
    if name in prefix_rows:
        current_name, count = prefix_rows[name]
        with (ROOT / "data" / current_name).open("rb") as f:
            payload = b"".join(next(f) for _ in range(count))
        return hashlib.sha256(payload).hexdigest()
    if name in {"manifest.json", "quality_flags.json"}:
        return sha(ROOT / "runs/expansion_2000" / ("legacy_" + name))
    return sha(ROOT / "data" / name)


def responses(run):
    rows = read_jsonl(Path(run) / "responses.jsonl")
    require(len({key(r) for r in rows}) == len(rows), "Duplicate responses.")
    for r in rows:
        require(identity(r) == r["response_sha256"], f"Response identity changed: {key(r)}")
    return rows


def bind_manifest(path, value):
    path = Path(path)
    if path.exists():
        require(read_json(path) == value, f"Configuration or inputs changed; use a new run directory: {path}")
    else:
        write_json(path, value)


def load_backend(name, model):
    profile = model_profile(read_json(Path(model) / "download_manifest.json")["model_id"])
    require(name in profile["backends"], f"{profile['model_id']} requires one of {profile['backends']}")
    if name == "mlx":
        from backend_mlx import Backend
    else:
        from backend_cuda import Backend
    return Backend(Path(model).resolve())


def validate_model(path):
    manifest = read_json(path / "download_manifest.json")
    profile = model_profile(manifest["model_id"])
    require(manifest["revision"] == profile["revision"], "Wrong checkpoint revision.")
    require({"config.json", "tokenizer_config.json"} <= set(manifest["artifact_sha256"])
            and any(name.endswith(".safetensors") for name in manifest["artifact_sha256"]), "Incomplete checkpoint manifest.")
    for name, digest in manifest["artifact_sha256"].items():
        require(sha(path / name) == digest, f"Model artifact changed: {name}")
    cfg = read_json(path / "config.json")
    text = cfg.get("text_config", cfg)
    require(not cfg.get("quantization") and not cfg.get("quantization_config"), "Use original unquantized weights.")
    require(not text.get("quantization") and not text.get("quantization_config"), "Use original unquantized weights.")
    require(cfg["model_type"] == profile["model_type"], "Unexpected model type.")
    require(text["num_hidden_layers"] == profile["num_hidden_layers"] and text["hidden_size"] == profile["hidden_size"]
            and text.get("tie_word_embeddings", True), "Unexpected text architecture.")
    if profile["model_id"] == QWEN_ID:
        require(text["layer_types"] == profile["layer_types"], "Unexpected block order.")
    else:
        require(text["sliding_window"] == 512 and text["sliding_window_pattern"] == 6
                and text.get("final_logit_softcapping") is None, "Unexpected Gemma attention/readout configuration.")
    return cfg


def run_manifest(backend, prompt_keys):
    profile = backend.profile
    packages = ["numpy", "matplotlib", "transformers", "huggingface-hub"]
    packages += ["mlx", "mlx-lm"] if backend.name == "mlx" else ["torch"]
    return {"model_id": profile["model_id"], "model_revision": profile["revision"], "backend": backend.name,
            "model_label": profile["label"], "num_hidden_layers": backend.n_layers,
            "hidden_size": backend.hidden_size, "layer_types": backend.block_types,
            "packages": {p: importlib.metadata.version(p) for p in packages},
            "hardware": backend.hardware(), "dtype": "bfloat16", "parameter_tensor_dtypes": backend.precision(), "probability_dtype": "float32",
            "system_prompt": SYSTEM, "enable_thinking": profile["enable_thinking"], "temperature": 0, "generation_seed": 42,
            "max_new_tokens": 48, "max_prompt_tokens": 1024, "batch_size": 1,
            "eos_token_ids": sorted(backend.eos),
            "prompt_keys": prompt_keys, "chat_template_sha256": profile["chat_template_sha256"],
            "input_sha256": {p.name: sha(p) for p in sorted((ROOT / "data").glob("*")) if p.is_file()},
            "code_sha256": {p.name: sha(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
            "execution": backend.execution}


def check_run(run, backend):
    manifest = read_json(Path(run) / "run_manifest.json")
    require(run_manifest(backend, manifest["prompt_keys"]) == manifest, "Run provenance changed; use a new run directory.")


def prompt_ids(tokenizer, question, profile=None):
    profile = profile or model_profile()
    require(hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest() == profile["chat_template_sha256"], "Chat template mismatch.")
    kwargs = {} if profile["enable_thinking"] is None else {"enable_thinking": profile["enable_thinking"]}
    prompt = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
                                           tokenize=False, add_generation_prompt=True, **kwargs)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    require(1 < len(ids) <= 1024, "Prompt length outside protocol; do not truncate.")
    return ids


def token_metrics(z, lp, token):
    import numpy as np
    return {"logit": float(z[token]), "logprob": float(lp[token]), "probability": float(np.exp(float(lp[token]))),
            "rank": int(np.count_nonzero(z > z[token]) + 1)}
