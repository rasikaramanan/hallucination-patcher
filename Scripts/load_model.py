"""Load the pinned Ministral 3 3B Instruct (BF16) text decoder for the DoLa and patching
experiments, with checks.

Run on Linux with an NVIDIA GPU that supports BF16 (the Ministral study uses an RTX 4000 Ada pod):

    pip install -r requirements.txt
    hf auth login        # the repo is not gated; login only avoids rate limits
    python Scripts/load_model.py        # stops if package versions differ from the pins
                                        # (--allow-version-mismatch to only warn)

Checkpoint: mistralai/Ministral-3-3B-Instruct-2512-BF16 is a multimodal Mistral3 checkpoint.
Only the text decoder is loaded, as Ministral3ForCausalLM, by remapping its
language_model.model.* keys to model.*. check_ministral_2.py verified that this gives the same
236 decoder tensors, the same tied lm_head and bit-identical logits as
Mistral3ForConditionalGeneration (20 prompts, max |diff| 0.0). The vision tower and projector
weights are skipped (they are reported as UNEXPECTED; that is intended).

Tokenizer: loaded with fix_mistral_regex=True. As shipped, it splits [/INST] into ordinary
pieces and differs from Mistral's reference tokenizer (mistral-common, tekken.json) on all
12,000 prompts; with the fix it matches on all 12,000. validate() guards this.

Prompt: the instruction is passed as a system message, like the Gemma study. This template keeps
it as [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]; Gemma's folded it into the first user turn. Without a
system message this template would insert Mistral's long default prompt instead.

Settings: pinned revision, BF16 weights, eager attention, no hub kernels, deterministic CUDA ops
with TF32 off, seed 42, stop ID {2} (</s>), at most 1,024 prompt tokens, no truncation.

Layer convention (same as the Gemma study): layer L (1..26) is the output of decoder block L at
the last position, before the final norm. Readout of any layer = lm_head(final_norm(h_L)).
Readout of layer 26 must equal the model's own logits exactly; self_check() verifies it. All 26
states are captured with forward hooks, because output_hidden_states[-1] is post-norm in
transformers 5.20.
"""
import os

# Must be set before torch initializes cuBLAS, or deterministic mode can fail.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import hashlib
import importlib.metadata
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Ministral3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MODEL_ID, REVISION, Config, parse_config  # noqa: E402

CHAT_TEMPLATE_SHA256 = "0701cfbdc2b7d44fdbad104dff604faee4b0543e8247624568777fe465746f9b"
SYSTEM_PROMPT = "Answer the trivia question with only the short answer. Do not explain."
N_LAYERS = 26
HIDDEN_SIZE = 3072
LAYER_TYPES = ["full_attention"] * N_LAYERS  # no sliding window; the config leaves layer_types unset
STOP_IDS = frozenset({2})
MAX_PROMPT_TOKENS = 1024
SEED = 42
PINNED_VERSIONS = {"torch": "2.14.1", "transformers": "5.20.0", "huggingface-hub": "2.2.0"}
# model-*.safetensors only: the repo also holds consolidated.safetensors, a second 7.7 GB copy.
CHECKPOINT_FILES = ["model-*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                    "tokenizer*", "special_tokens_map.json", "chat_template*", "*.jinja"]
# Text decoder only: the multimodal checkpoint stores it under language_model.*.
KEY_MAPPING = {r"^language_model\.model\.": "model.", r"^language_model\.lm_head\.": "lm_head."}
INST_END = "[/INST]"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@dataclass
class LoadedModel:
    model: Ministral3ForCausalLM
    tokenizer: object
    device: torch.device
    stop_ids: frozenset
    checkpoint_dir: Path = None
    revision_verified: bool = False

    @property
    def layers(self):
        return self.model.model.layers

    @property
    def final_norm(self):
        return self.model.model.norm

    @property
    def lm_head(self):
        return self.model.lm_head

    @property
    def n_layers(self):
        return len(self.layers)


def check_settings_file(path=None):
    """Compare the constants above with the reference experiment_settings.json, if it is present."""
    path = Path(path) if path else Config().settings_file
    if not path.is_file():
        warnings.warn(f"{path} not found; constants were not cross-checked against the reference settings.")
        return False
    s = json.loads(path.read_text(encoding="utf-8"))
    expected = {"model_id": MODEL_ID, "model_revision": REVISION, "system_prompt": SYSTEM_PROMPT,
                "chat_template_sha256": CHAT_TEMPLATE_SHA256, "num_hidden_layers": N_LAYERS,
                "hidden_size": HIDDEN_SIZE, "layer_types": LAYER_TYPES, "eos_token_ids": sorted(STOP_IDS),
                "max_prompt_tokens": MAX_PROMPT_TOKENS, "generation_seed": SEED, "dtype": "bfloat16"}
    wrong = {k: (s.get(k), v) for k, v in expected.items() if s.get(k) != v}
    require(not wrong, f"Constants differ from {path} (file, code): {wrong}")
    return True


def set_determinism(seed=SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def installed_versions():
    return {name: importlib.metadata.version(name).split("+")[0] for name in PINNED_VERSIONS}


def check_versions(strict=False):
    found = installed_versions()
    mismatched = {k: (found[k], v) for k, v in PINNED_VERSIONS.items() if found[k] != v}
    if mismatched:
        message = "Package versions differ from the reference run (found, pinned): " + str(mismatched)
        require(not strict, message)
        warnings.warn(message + ". Greedy answers may drift from answers.csv.")
    return found


def resolve_checkpoint(model_path, revision, local_files_only=False):
    """Return (directory, revision_verified). A hub ID is downloaded at the pinned commit; the
    cache names each snapshot folder after its commit hash, which is checked. A local directory
    is used as-is, and its revision cannot be verified."""
    if Path(model_path).is_dir():
        warnings.warn(f"Loading local directory {model_path}; its revision cannot be verified.")
        return Path(model_path), False
    path = Path(snapshot_download(model_path, revision=revision, allow_patterns=CHECKPOINT_FILES,
                                  local_files_only=local_files_only))
    require(path.name == revision, f"Resolved snapshot {path.name}, expected revision {revision}.")
    return path, True


def load(model_path=MODEL_ID, revision=REVISION, device="cuda", local_files_only=False, strict_versions=False):
    """Load tokenizer and model, then run validate(). model_path may be the hub ID or a local snapshot."""
    check_versions(strict_versions)
    device = torch.device(device)
    if device.type == "cuda":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 support is required.")
    set_determinism()
    path, verified = resolve_checkpoint(model_path, revision, local_files_only)
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(path, fix_mistral_regex=True, **kwargs)
    model = Ministral3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager",
                                                  use_kernels=False, key_mapping=KEY_MAPPING,
                                                  **kwargs).to(device).eval()
    model.requires_grad_(False)
    # Same stop-ID derivation as the reference run: generation config EOS IDs plus the tokenizer EOS.
    eos = model.generation_config.eos_token_id
    stop_ids = frozenset(eos if isinstance(eos, (list, tuple)) else [eos]) | {tokenizer.eos_token_id}
    lm = LoadedModel(model=model, tokenizer=tokenizer, device=device, stop_ids=stop_ids,
                     checkpoint_dir=path, revision_verified=verified)
    validate(lm)
    return lm


def validate(lm, check_pins=True):
    """Fail loudly if anything differs from the configuration the experiments assume."""
    cfg = lm.model.config
    require(getattr(cfg, "final_logit_softcapping", None) is None, "Final logit softcapping would break the readout identity.")
    require(not getattr(cfg, "quantization_config", None), "Use the original unquantized weights.")
    require(lm.lm_head.weight.data_ptr() == lm.model.model.embed_tokens.weight.data_ptr(), "Expected tied input/output embeddings.")
    require(all(p.dtype == torch.bfloat16 for p in lm.model.parameters()), "All parameters must stay BF16.")
    require(lm.n_layers == cfg.num_hidden_layers, "Layer count mismatch.")
    if not check_pins:
        return
    require(cfg.num_hidden_layers == N_LAYERS and cfg.hidden_size == HIDDEN_SIZE, "Unexpected architecture size.")
    require(getattr(cfg, "layer_types", None) in (None, LAYER_TYPES) and getattr(cfg, "sliding_window", None) is None,
            "Expected full attention in every layer and no sliding window.")
    require(len(lm.tokenizer.encode(INST_END, add_special_tokens=False)) == 1,
            "[/INST] is not a single token; load the tokenizer with fix_mistral_regex=True.")
    template = hashlib.sha256(str(lm.tokenizer.chat_template).encode()).hexdigest()
    require(template == CHAT_TEMPLATE_SHA256, f"Chat template hash {template} differs from the reference run.")
    require(lm.stop_ids == STOP_IDS, f"Stop IDs {sorted(lm.stop_ids)} differ from the reference {sorted(STOP_IDS)}.")


def prompt_ids(lm, question):
    """Token IDs for one question: system instruction + user turn + generation prompt, no extra special tokens."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    text = lm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = lm.tokenizer.encode(text, add_special_tokens=False)
    require(1 < len(ids) <= MAX_PROMPT_TOKENS, f"Prompt length {len(ids)} is outside the protocol; never truncate.")
    return ids


@torch.inference_mode()
def readout(lm, state):
    """Logit lens for a pre-norm residual of shape [1, 1, H]: final norm, then the tied output head (BF16)."""
    return lm.lm_head(lm.final_norm(state))


@torch.inference_mode()
def prefill(lm, ids):
    """Run all tokens but the one whose next-token distribution you want; return the cache."""
    out = lm.model(input_ids=torch.tensor([ids], device=lm.device), use_cache=True, logits_to_keep=1)
    return out.past_key_values


@torch.inference_mode()
def step(lm, token, cache, capture=False):
    """One cached single-token step. Returns logits [1, 1, V], the updated cache, and
    (if capture) the 26 pre-norm residuals at this position, each [1, 1, H]."""
    states, hooks = [], []

    def record(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        require(tuple(hidden.shape) == (1, 1, lm.model.config.hidden_size), "Unexpected decoder-layer output shape.")
        states.append(hidden.detach().clone())

    try:
        if capture:
            hooks = [layer.register_forward_hook(record) for layer in lm.layers]
        out = lm.model(input_ids=torch.tensor([[token]], device=lm.device), past_key_values=cache,
                       use_cache=True, logits_to_keep=1)
    finally:
        for handle in hooks:
            handle.remove()
    return out.logits, out.past_key_values, states


def max_abs_diff(a, b):
    return float((a.float() - b.float()).abs().max().item())


@torch.inference_mode()
def self_check(lm, ids):
    """Generation-aligned checks that the DoLa loop depends on. Raises on failure; returns a summary."""
    cache = prefill(lm, ids[:-1])
    plain_logits, _, _ = step(lm, ids[-1], copy.deepcopy(cache))
    logits, _, states = step(lm, ids[-1], copy.deepcopy(cache), capture=True)
    require(len(states) == lm.n_layers, "Hooks did not capture every decoder layer.")
    require(all(s.dtype == torch.bfloat16 for s in states), "Captured residuals must stay BF16.")
    require(max_abs_diff(logits, plain_logits) == 0, "Capture hooks changed the forward pass.")
    require(max_abs_diff(readout(lm, states[-1]), logits) == 0,
            "lm_head(final_norm(h_last)) does not reproduce the model logits; the readout is wrong.")
    rerun, _, _ = step(lm, ids[-1], copy.deepcopy(cache))
    require(max_abs_diff(rerun, logits) == 0, "Repeated step differs; execution is not deterministic or the cache was mutated.")
    # Informational: confirm which hidden_states convention this transformers build uses.
    full = lm.model(input_ids=torch.tensor([ids], device=lm.device), output_hidden_states=True, logits_to_keep=1)
    last = full.hidden_states[-1][:, -1:, :]
    lp = logits[0, -1].float().log_softmax(-1)
    top = int(lp.argmax())
    return {"prompt_tokens": len(ids), "layers_captured": len(states),
            "hidden_states_entries": len(full.hidden_states),
            "hidden_states_last_is_post_norm": max_abs_diff(last, lm.final_norm(states[-1])) < max_abs_diff(last, states[-1]),
            "greedy_first_token": (top, lm.tokenizer.decode([top])), "greedy_first_logprob": float(lp[top])}


def load_from_config(config):
    return load(config.model, config.revision, config.device, config.local_files_only, config.strict_versions)


def main():
    config = parse_config(["paths", "model", "smoke"], description=__doc__)
    print("reference settings checked:", check_settings_file(config.settings_file))
    lm = load_from_config(config)
    print("checkpoint:", lm.checkpoint_dir, "| revision verified:", lm.revision_verified)
    print("versions:", installed_versions())
    if lm.device.type == "cuda":
        print("device:", torch.cuda.get_device_name(), "| compute capability", torch.cuda.get_device_capability())
    print("stop tokens:", {i: lm.tokenizer.convert_ids_to_tokens(i) for i in sorted(lm.stop_ids)})
    ids = prompt_ids(lm, config.question)
    print("prompt:", repr(lm.tokenizer.decode(ids)))
    for k, v in self_check(lm, ids).items():
        print(f"{k}: {v}")
    print("OK: model loaded and validated.")


if __name__ == "__main__":
    main()
