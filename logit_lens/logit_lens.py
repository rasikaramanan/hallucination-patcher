"""Logit-lens decoding for runs saved by save_activations.py.

Two views:
  1. prompt_lens  - decode the saved last-prompt-token state at every saved
     depth (E + each transformer layer): what does each layer predict as the
     FIRST answer token? Works purely from the saved NPZ plus the model's
     final norm and unembedding.
  2. answer_lens  - teacher-force prompt + the model's own greedy answer and
     decode every layer at every answer position: at which depth does each
     generated token become (and stay) the top-1 prediction?

Final-layer gotcha: in HF Qwen2 the last entry of `output_hidden_states` is
already passed through the final RMSNorm, while every other entry is a raw
residual. Applying the norm again distorts the final layer (the norm has a
learned scale, so it is not idempotent). build_lens_head() detects which case
holds by comparing against the model's real logits, so nothing is assumed.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

# Edit these defaults here, or override them in the function calls.
TOP_K = 5
LOGIT_ATOL = 0.5  # max |lens - real| allowed for the final layer (bf16 logits)


@dataclass
class LensHead:
    norm: Any
    lm_head: Any
    final_is_normed: bool
    dtype: Any


def layer_label(index: int) -> str:
    return "E" if index == 0 else str(index)


def _final_norm(model):
    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    norm = getattr(decoder, "norm", None)
    if norm is None:
        raise AttributeError("Could not find the decoder's final norm at `.norm`")
    return norm


def lens_logits(head: LensHead, states, *, final_layer: bool):
    """Decode hidden states (..., hidden) from ONE saved depth into float32 logits."""
    import torch

    h = torch.as_tensor(states).to(device=head.norm.weight.device, dtype=head.dtype)
    if not (final_layer and head.final_is_normed):
        h = head.norm(h)
    return head.lm_head(h.to(head.lm_head.weight.device)).float()


def build_lens_head(model_bundle, records, states, row: int = 0) -> LensHead:
    """Check the run matches the loaded model and detect whether the saved final
    state is already normalized, by reproducing the model's real logits."""
    import torch

    saved = {(r["model_id"], r["model_revision"]) for r in records}
    loaded = (model_bundle.model_id, model_bundle.revision)
    if saved != {loaded}:
        raise ValueError(f"Run was saved with {saved}; loaded model is {loaded}")
    model = model_bundle.model
    norm, lm_head = _final_norm(model), model.get_output_embeddings()

    ids = torch.tensor([records[row]["prompt_token_ids"]], device=model_bundle.device)
    with torch.inference_mode():
        real = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        errors = {}
        for normed in (True, False):
            head = LensHead(norm, lm_head, normed, model_bundle.dtype)
            lens = lens_logits(head, states[row, -1], final_layer=True)
            errors[normed] = (lens.to(real.device) - real).abs().max().item()
    final_is_normed = min(errors, key=errors.get)
    print(f"Final-layer max |lens - real| logit error: already-normed={errors[True]:.4f}, "
          f"re-normed={errors[False]:.4f} -> final_is_normed={final_is_normed}")
    if errors[final_is_normed] > LOGIT_ATOL:
        raise RuntimeError("Neither variant reproduces the model's logits; the saved "
                           "states may come from a different model or prompt")
    return LensHead(norm, lm_head, final_is_normed, model_bundle.dtype)


def prompt_lens(model_bundle, records, states, head: LensHead, top_k: int = TOP_K):
    """Lens on the saved last-prompt-token states.

    Returns (DataFrame with one row per question x depth, dict of (questions, depths)
    arrays). The tracked target is the final layer's top-1 token, i.e. the model's
    greedy first answer token.
    """
    import pandas as pd
    import torch

    tokenizer = model_bundle.tokenizer
    n_questions, n_depths, _ = states.shape
    metrics = {name: np.zeros((n_questions, n_depths)) for name in
               ("kl_to_final", "entropy", "target_rank", "target_prob")}
    target_ids, rows = [], []
    with torch.inference_mode():
        for q, record in enumerate(records):
            logits = torch.stack([
                lens_logits(head, states[q, d], final_layer=(d == n_depths - 1))
                for d in range(n_depths)
            ])
            logp = torch.log_softmax(logits, dim=-1)
            p = logp.exp()
            final_logp = logp[-1]
            target = int(final_logp.argmax())
            target_ids.append(target)
            target_logp = logp[:, target:target + 1]
            values = {
                # KL(final || layer): how far each layer is from the model's output.
                "kl_to_final": (final_logp.exp() * (final_logp - logp)).sum(-1),
                "entropy": -(p * logp).sum(-1),
                "target_rank": (logp > target_logp).sum(-1),  # 0 = top-1
                "target_prob": target_logp.exp().squeeze(-1),
            }
            for name, value in values.items():
                metrics[name][q] = value.cpu().numpy()
            top_p, top_i = p.topk(top_k, dim=-1)
            for d in range(n_depths):
                rows.append({
                    "activation_row": record["activation_row"],
                    "dataset_index": record["dataset_index"],
                    "depth": d, "layer": layer_label(d),
                    "top1": tokenizer.decode([int(top_i[d, 0])]),
                    "top_tokens": [tokenizer.decode([int(i)]) for i in top_i[d]],
                    "top_probs": [round(float(x), 4) for x in top_p[d]],
                    "first_answer_token": tokenizer.decode([target]),
                    **{name: float(metrics[name][q, d]) for name in metrics},
                })
    metrics["target_ids"] = np.asarray(target_ids)
    return pd.DataFrame(rows), metrics


def answer_token_ids(model_bundle, record) -> list[int]:
    """Exact greedy answer IDs: saved ones if present, else regenerated and verified."""
    import torch

    if "answer_token_ids" in record:
        return list(record["answer_token_ids"])
    model, tokenizer = model_bundle.model, model_bundle.tokenizer
    ids = torch.tensor([record["prompt_token_ids"]], device=model_bundle.device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=record["max_new_tokens"], do_sample=False, num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer_ids = generated[0, ids.shape[1]:].tolist()
    if tokenizer.decode(answer_ids, skip_special_tokens=True).strip() != record["answer"]:
        raise RuntimeError(f"Regenerated answer differs from the saved one for row "
                           f"{record['activation_row']}; save answer_token_ids instead")
    return answer_ids


def answer_lens(model_bundle, record, head: LensHead) -> dict:
    """Lens at every depth for every token of the model's own answer (teacher-forced)."""
    import torch

    tokenizer = model_bundle.tokenizer
    answer_ids = answer_token_ids(model_bundle, record)
    prompt_ids = record["prompt_token_ids"]
    ids = torch.tensor([prompt_ids + answer_ids], device=model_bundle.device)
    positions = slice(len(prompt_ids) - 1, len(prompt_ids) - 1 + len(answer_ids))
    with torch.inference_mode():
        hidden_states = model_bundle.model(
            input_ids=ids, output_hidden_states=True, use_cache=False
        ).hidden_states
        n_depths = len(hidden_states)
        targets = torch.tensor(answer_ids, device=head.lm_head.weight.device)[:, None]
        rank = np.zeros((n_depths, len(answer_ids)), dtype=np.int64)
        prob = np.zeros((n_depths, len(answer_ids)))
        for d, h in enumerate(hidden_states):
            logp = torch.log_softmax(
                lens_logits(head, h[0, positions], final_layer=(d == n_depths - 1)), dim=-1
            )
            target_logp = logp.gather(-1, targets)
            rank[d] = (logp > target_logp).sum(-1).cpu().numpy()
            prob[d] = target_logp.exp().squeeze(-1).cpu().numpy()
    if (rank[-1] != 0).any():
        print(f"Warning: final layer is not top-1 for {(rank[-1] != 0).sum()} answer "
              "token(s); expected only from bf16 ties")
    # Commit depth: first depth from which the token stays top-1 through the output.
    stays_top1 = np.flip(np.cumprod(np.flip(rank == 0, axis=0), axis=0), axis=0).astype(bool)
    commit = np.where(stays_top1.any(0), stays_top1.argmax(0), n_depths - 1)
    return {
        "tokens": [tokenizer.decode([i]) for i in answer_ids],
        "token_ids": answer_ids, "rank": rank, "prob": prob, "commit_depth": commit,
    }


def plot_prompt_lens(metrics, records):
    import matplotlib.pyplot as plt

    n_depths = metrics["kl_to_final"].shape[1]
    depths = np.arange(n_depths)
    ticks = sorted({0, n_depths - 1, *range(4, n_depths, 4)})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    panels = [
        ("kl_to_final", "KL(final || layer) [nats]", "linear"),
        ("target_rank", "Rank of first answer token + 1", "log"),
        ("entropy", "Lens entropy [nats]", "linear"),
    ]
    for ax, (name, label, scale) in zip(axes, panels):
        values = metrics[name] + (1 if name == "target_rank" else 0)
        for row in values:
            ax.plot(depths, row, color="gray", alpha=0.3, lw=1)
        ax.plot(depths, np.median(values, axis=0), color="tab:blue", lw=2, label="median")
        ax.set_yscale(scale)
        ax.set_xticks(ticks, [layer_label(t) for t in ticks])
        ax.set_xlabel("Embedding output E, then transformer layer")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle(f"Logit lens at the last prompt token ({len(records)} questions)")
    fig.tight_layout()
    plt.show()


def plot_answer_lens(result, record, max_tokens: int = 40):
    import matplotlib.pyplot as plt

    rank = result["rank"][:, :max_tokens]
    tokens = [repr(t)[1:-1] for t in result["tokens"][:max_tokens]]
    n_depths = rank.shape[0]
    ticks = sorted({0, n_depths - 1, *range(4, n_depths, 4)})
    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(tokens)), 6))
    image = ax.imshow(np.log10(rank + 1), aspect="auto", origin="lower",
                      cmap="viridis_r", interpolation="nearest")
    ax.scatter(range(len(tokens)), result["commit_depth"][:max_tokens],
               marker="_", s=120, color="red", label="commit depth")
    ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=8)
    ax.set_yticks(ticks, [layer_label(t) for t in ticks])
    ax.set_xlabel("Generated answer token")
    ax.set_ylabel("Embedding output E, then transformer layer")
    ax.set_title(f"Row {record['dataset_index']}: {record['question']}", fontsize=10)
    ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax, label="log10(rank of generated token + 1)")
    fig.tight_layout()
    plt.show()
