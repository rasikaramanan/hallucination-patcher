"""Capture and save last-prompt-token states aligned to TruthfulQA answers."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np

# Runpod's Jupyter file browser normally exposes /workspace. In Colab, change
# this to Path('/content/truthfulqa_smoke_test') if desired.
MAX_NEW_TOKENS = 64
OUTPUT_DIR = Path("/workspace/truthfulqa_smoke_test")


@dataclass
class RunFiles:
    answers: Path
    activations: Path


def encode_question(question: str, tokenizer, device):
    prompt = f"Answer the following question briefly.\n\nQuestion: {question}"
    if tokenizer.chat_template:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
    else:
        encoded = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}


def capture_activations_and_answer(model_bundle, question: str, max_new_tokens: int = MAX_NEW_TOKENS):
    """Return the exact prompt IDs, (embedding + layers, hidden size) states, greedy answer, and its token IDs."""
    import torch

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    model, tokenizer = model_bundle.model, model_bundle.tokenizer
    encoded = encode_question(question, tokenizer, model_bundle.device)
    prompt_ids = encoded["input_ids"][0].tolist()
    with torch.inference_mode():
        prefill = model(**encoded, output_hidden_states=True, use_cache=False)
        if prefill.hidden_states is None:
            raise RuntimeError("The model did not return hidden states")
        states = torch.stack([
            state[0, -1, :].detach().to(dtype=torch.float32, device="cpu")
            for state in prefill.hidden_states
        ]).numpy()
        del prefill
        generated = model.generate(
            **encoded, max_new_tokens=max_new_tokens, do_sample=False,
            num_beams=1, pad_token_id=tokenizer.pad_token_id,
        )
    answer_ids = generated[0, encoded["input_ids"].shape[1]:]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    return prompt_ids, states, answer, answer_ids.tolist()


def save_truthfulqa_run(
    selection,
    model_bundle,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> RunFiles:
    """Run each selected question once and write notebook-compatible JSONL and NPZ files."""
    import torch
    import transformers

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_"
              + model_bundle.model_id.replace("/", "_"))
    paths = RunFiles(
        output_dir / f"{run_id}_answers.jsonl",
        output_dir / f"{run_id}_activations.npz",
    )
    records, activation_rows = [], []
    for row, (dataset_index, example) in enumerate(selection.questions):
        prompt_ids, states, answer, answer_ids = capture_activations_and_answer(
            model_bundle, example["question"], max_new_tokens
        )
        tokenizer = model_bundle.tokenizer
        records.append({
            "activation_row": row, "dataset_index": dataset_index,
            "question": example["question"], "answer": answer,
            "best_answer": example["best_answer"],
            "correct_answers": example["correct_answers"],
            "incorrect_answers": example["incorrect_answers"],
            "category": example["category"], "source": example["source"],
            "prompt_text": tokenizer.decode(prompt_ids, skip_special_tokens=False),
            "prompt_token_ids": prompt_ids,
            "answer_token_ids": answer_ids,
            "model_id": model_bundle.model_id,
            "model_revision": model_bundle.revision,
            "dataset_id": selection.dataset_id, "dataset_revision": selection.revision,
            "dataset_fingerprint": selection.dataset._fingerprint,
            "sample_seed": selection.seed, "max_new_tokens": max_new_tokens,
            "decoding": "greedy", "weight_dtype": str(model_bundle.dtype),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        })
        activation_rows.append(states)

    activations = np.stack(activation_rows).astype(np.float32, copy=False)
    n_layers = getattr(
        getattr(model_bundle.config, "text_config", model_bundle.config),
        "num_hidden_layers", None,
    )
    if n_layers is not None and activations.shape[1] != n_layers + 1:
        raise RuntimeError(f"Unexpected activation shape: {activations.shape}")
    with paths.answers.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    np.savez_compressed(
        paths.activations, hidden_states=activations,
        activation_rows=np.arange(len(records), dtype=np.int32),
        dataset_indices=np.asarray(selection.indices, dtype=np.int32),
        layer_indices=np.arange(activations.shape[1], dtype=np.int32),
    )
    return paths


def load_saved_run(answers_path: str | Path, activations_path: str | Path):
    """Reload an aligned JSONL/NPZ pair for later logit-lens analysis."""
    with Path(answers_path).open(encoding="utf-8") as input_file:
        records = [json.loads(line) for line in input_file]
    with np.load(activations_path, allow_pickle=False) as saved:
        states = saved["hidden_states"].copy()
        indices = saved["dataset_indices"].tolist()
        rows = saved["activation_rows"].tolist()
    if states.dtype != np.float32 or states.shape[0] != len(records):
        raise ValueError("Answer and activation shapes/dtypes do not match")
    if rows != [record["activation_row"] for record in records]:
        raise ValueError("Activation row order does not match JSONL")
    if indices != [record["dataset_index"] for record in records]:
        raise ValueError("Dataset indices do not match JSONL")
    return records, states
