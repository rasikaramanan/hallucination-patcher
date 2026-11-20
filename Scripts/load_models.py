"""Load Gemma 3 1B IT and Ministral 3 3B Instruct (BF16) for the cross-model study, with checks.

Run on Linux with an NVIDIA GPU that supports BF16 (the study uses an RTX 4000 Ada pod):

    pip install -r requirements.txt
    hf auth login                      # accept the Gemma license on its model page first
    python -I Scripts/load_models.py   # loads both models, validates them, runs self_check on each
                                       # --only gemma | ministral, --allow-version-mismatch

Each model has a pinned PROFILE (checkpoint, revision, class, size, stop IDs, template hash,
loading options). validate() checks a loaded model against its own profile.

Both models: BF16 weights, eager attention, no hub kernels, deterministic CUDA ops with TF32 off,
seed 42, the same instruction passed as a system message. Prompt caps: TriviaQA 1,024 tokens
(default), LIMA 2,048 tokens (explicit dataset="lima"); never truncate.

Model-specific choices (verified in the Gemma and Ministral studies):
  Gemma      the template folds the system message into the first user turn.
  Ministral  the checkpoint is multimodal; only the text decoder is loaded, as Ministral3ForCausalLM,
             by remapping language_model.* keys (identical weights and logits to the multimodal
             class). The tokenizer needs fix_mistral_regex=True: as shipped it splits [/INST] and
             differs from mistral-common on all 12,000 prompts. Only the model-*.safetensors shards
             are downloaded (the repo also holds consolidated.safetensors, a second 7.7 GB copy).

Layer convention (both models): layer L (1..26) is the output of decoder block L, before the
final norm, captured with forward hooks. readout = lm_head(final_norm(h_L)); for L = 26 it must
equal the model's own logits exactly (self_check).

The cross-model site is the last prompt token: last_token_states() prefills prompt[:-1] and runs
the last token as one cached step, like generation, returning all 26 states there.
"""
import os

# Must be set before torch initializes cuBLAS, or deterministic mode can fail.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata  # noqa: E402
import warnings  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer, Gemma3ForCausalLM, Ministral3ForCausalLM  # noqa: E402

SYSTEM_PROMPT = "Answer the trivia question with only the short answer. Do not explain."
MAX_PROMPT_TOKENS = 1024
LIMA_MAX_PROMPT_TOKENS = 2048
SEED = 42
PINNED_VERSIONS = {"torch": "2.14.1", "transformers": "5.20.0", "huggingface-hub": "2.2.0"}
SMOKE_QUESTION = "Which element is mixed with gold to make red gold?"


@dataclass(frozen=True)
class Profile:
    name: str
    model_id: str
    revision: str
    model_class: type
    n_layers: int
    hidden_size: int
    layer_types: tuple            # expected cfg.layer_types; None in the config is accepted if allow_unset_layer_types
    stop_ids: frozenset
    chat_template_sha256: str
    checkpoint_files: tuple
    tokenizer_kwargs: dict = field(default_factory=dict)
    model_kwargs: dict = field(default_factory=dict)
    allow_unset_layer_types: bool = False
    single_tokens: tuple = ()     # strings that must encode to exactly one token


GEMMA = Profile(
    name="gemma",
    model_id="google/gemma-3-1b-it",
    revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    model_class=Gemma3ForCausalLM,
    n_layers=26,
    hidden_size=1152,
    layer_types=tuple("full_attention" if i % 6 == 0 else "sliding_attention" for i in range(1, 27)),
    stop_ids=frozenset({1, 106}),
    chat_template_sha256="7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
    checkpoint_files=("*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
                      "tokenizer*", "special_tokens_map.json", "added_tokens.json", "chat_template*", "*.jinja"),
)

MINISTRAL = Profile(
    name="ministral",
    model_id="mistralai/Ministral-3-3B-Instruct-2512-BF16",
    revision="b6d637bef2393152b3da2b2fde72eecdee30557e",
    model_class=Ministral3ForCausalLM,
    n_layers=26,
    hidden_size=3072,
    layer_types=tuple(["full_attention"] * 26),
    stop_ids=frozenset({2}),
    chat_template_sha256="0701cfbdc2b7d44fdbad104dff604faee4b0543e8247624568777fe465746f9b",
    checkpoint_files=("model-*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                      "tokenizer*", "special_tokens_map.json", "chat_template*", "*.jinja"),
    tokenizer_kwargs={"fix_mistral_regex": True},
    model_kwargs={"key_mapping": {r"^language_model\.model\.": "model.", r"^language_model\.lm_head\.": "lm_head."}},
    allow_unset_layer_types=True,
    single_tokens=("[/INST]",),
)

PROFILES = {p.name: p for p in (GEMMA, MINISTRAL)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@dataclass
class LoadedModel:
    profile: Profile
    model: object
    tokenizer: object
    device: torch.device
    stop_ids: frozenset
    checkpoint_dir: Path = None
    revision_verified: bool = False

    @property
    def name(self):
        return self.profile.name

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

    @property
    def hidden_size(self):
        return self.model.config.hidden_size


def set_determinism(seed=SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def installed_versions():
    return {name: importlib.metadata.version(name).split("+")[0] for name in PINNED_VERSIONS}


def check_versions(strict=True):
    found = installed_versions()
    mismatched = {k: (found[k], v) for k, v in PINNED_VERSIONS.items() if found[k] != v}
    if mismatched:
        message = "Package versions differ from the pins (found, pinned): " + str(mismatched)
        require(not strict, message)
        warnings.warn(message)
    return found


def resolve_checkpoint(profile, model_path=None, local_files_only=False):
    """Return (directory, revision_verified). A hub ID is downloaded at the pinned commit and the
    snapshot folder name (the commit hash) is checked. A local directory cannot be verified."""
    model_path = model_path or profile.model_id
    if Path(model_path).is_dir():
        warnings.warn(f"Loading local directory {model_path}; its revision cannot be verified.")
        return Path(model_path), False
    path = Path(snapshot_download(model_path, revision=profile.revision, allow_patterns=list(profile.checkpoint_files),
                                  local_files_only=local_files_only))
    require(path.name == profile.revision, f"{profile.name}: resolved snapshot {path.name}, expected {profile.revision}.")
    return path, True


def load(profile, model_path=None, device="cuda", local_files_only=False, strict_versions=True):
    """Load one model by profile ("gemma", "ministral" or a Profile), then validate() it."""
    profile = PROFILES[profile] if isinstance(profile, str) else profile
    check_versions(strict_versions)
    device = torch.device(device)
    if device.type == "cuda":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 support is required.")
    set_determinism()
    path, verified = resolve_checkpoint(profile, model_path, local_files_only)
    common = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(path, **profile.tokenizer_kwargs, **common)
    model = profile.model_class.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager",
                                                use_kernels=False, **profile.model_kwargs, **common).to(device).eval()
    model.requires_grad_(False)
    # Stop IDs: generation-config EOS IDs plus the tokenizer EOS (same rule as both earlier studies).
    eos = model.generation_config.eos_token_id
    stop_ids = frozenset(eos if isinstance(eos, (list, tuple)) else [eos]) | {tokenizer.eos_token_id}
    lm = LoadedModel(profile=profile, model=model, tokenizer=tokenizer, device=device, stop_ids=stop_ids,
                     checkpoint_dir=path, revision_verified=verified)
    validate(lm)
    return lm


def load_both(device="cuda", local_files_only=False, strict_versions=True):
    """Gemma first (smaller), then Ministral; about 9 GB of GPU memory together."""
    return (load(GEMMA, device=device, local_files_only=local_files_only, strict_versions=strict_versions),
            load(MINISTRAL, device=device, local_files_only=local_files_only, strict_versions=strict_versions))


def validate(lm):
    """Fail loudly if the loaded model differs from its profile or the readout identity cannot hold."""
    p, cfg = lm.profile, lm.model.config
    require(getattr(cfg, "final_logit_softcapping", None) is None, f"{p.name}: final logit softcapping breaks the readout identity.")
    require(not getattr(cfg, "quantization_config", None), f"{p.name}: use the original unquantized weights.")
    require(lm.lm_head.weight.data_ptr() == lm.model.model.embed_tokens.weight.data_ptr(), f"{p.name}: expected tied embeddings.")
    require(all(t.dtype == torch.bfloat16 for t in lm.model.parameters()), f"{p.name}: all parameters must stay BF16.")
    require(lm.n_layers == cfg.num_hidden_layers == p.n_layers, f"{p.name}: layer count {lm.n_layers} != {p.n_layers}.")
    require(cfg.hidden_size == p.hidden_size, f"{p.name}: hidden size {cfg.hidden_size} != {p.hidden_size}.")
    layer_types = getattr(cfg, "layer_types", None)
    require((layer_types is None and p.allow_unset_layer_types) or tuple(layer_types or ()) == p.layer_types,
            f"{p.name}: unexpected attention layer types {layer_types}.")
    if p.allow_unset_layer_types:
        require(getattr(cfg, "sliding_window", None) is None, f"{p.name}: expected no sliding window.")
    template = hashlib.sha256(str(lm.tokenizer.chat_template).encode()).hexdigest()
    require(template == p.chat_template_sha256, f"{p.name}: chat template hash {template} differs from the pin.")
    require(lm.stop_ids == p.stop_ids, f"{p.name}: stop IDs {sorted(lm.stop_ids)} differ from {sorted(p.stop_ids)}.")
    for s in p.single_tokens:
        require(len(lm.tokenizer.encode(s, add_special_tokens=False)) == 1,
                f"{p.name}: {s!r} is not a single token; check the tokenizer options.")


def prompt_ids(lm, question, *, dataset="triviaqa"):
    """System + user + generation prompt; explicit LIMA cap, unchanged TriviaQA default, no truncation."""
    require(dataset in ("triviaqa", "lima"), f"Unknown prompt dataset: {dataset}")
    cap = LIMA_MAX_PROMPT_TOKENS if dataset == "lima" else MAX_PROMPT_TOKENS
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    text = lm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = lm.tokenizer.encode(text, add_special_tokens=False)
    require(1 < len(ids) <= cap,
            f"{lm.name}: {dataset} prompt length {len(ids)} exceeds the allowed range 2..{cap}; never truncate.")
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
    (if capture) the pre-norm output of every decoder block at this position, each [1, 1, H]."""
    states, hooks = [], []

    def record(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        require(tuple(hidden.shape) == (1, 1, lm.hidden_size), f"{lm.name}: unexpected decoder-layer output shape.")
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


@torch.inference_mode()
def last_token_states(lm, ids):
    """The cross-model site. Prefill prompt[:-1], run the last prompt token as one cached step with capture.
    Returns (states [n_layers, H] BF16 on the device, logits [V] BF16, cache over prompt[:-1])."""
    cache = prefill(lm, ids[:-1])
    logits, _, states = step(lm, ids[-1], copy.deepcopy(cache), capture=True)
    require(len(states) == lm.n_layers, f"{lm.name}: hooks did not capture every decoder layer.")
    return torch.cat([s[0] for s in states], dim=0), logits[0, -1], cache


def max_abs_diff(a, b):
    return float((a.float() - b.float()).abs().max().item())


@torch.inference_mode()
def self_check(lm, ids):
    """Generation-aligned checks the experiments depend on. Raises on failure; returns a summary."""
    cache = prefill(lm, ids[:-1])
    plain_logits, _, _ = step(lm, ids[-1], copy.deepcopy(cache))
    logits, _, states = step(lm, ids[-1], copy.deepcopy(cache), capture=True)
    require(len(states) == lm.n_layers, f"{lm.name}: hooks did not capture every decoder layer.")
    require(all(s.dtype == torch.bfloat16 for s in states), f"{lm.name}: captured residuals must stay BF16.")
    require(max_abs_diff(logits, plain_logits) == 0, f"{lm.name}: capture hooks changed the forward pass.")
    require(max_abs_diff(readout(lm, states[-1]), logits) == 0,
            f"{lm.name}: lm_head(final_norm(h_last)) does not reproduce the model logits.")
    rerun, _, _ = step(lm, ids[-1], copy.deepcopy(cache))
    require(max_abs_diff(rerun, logits) == 0, f"{lm.name}: repeated step differs (non-determinism or cache mutation).")
    stacked, last_logits, _ = last_token_states(lm, ids)
    require(max_abs_diff(last_logits, logits[0, -1]) == 0, f"{lm.name}: last_token_states() disagrees with step().")
    full = lm.model(input_ids=torch.tensor([ids], device=lm.device), output_hidden_states=True, logits_to_keep=1)
    last = full.hidden_states[-1][:, -1:, :]
    lp = logits[0, -1].float().log_softmax(-1)
    top = int(lp.argmax())
    return {"prompt_tokens": len(ids), "layers_captured": len(states), "state_shape": tuple(stacked.shape),
            "hidden_states_last_is_post_norm": max_abs_diff(last, lm.final_norm(states[-1])) < max_abs_diff(last, states[-1]),
            "greedy_first_token": (top, lm.tokenizer.decode([top])), "greedy_first_logprob": float(lp[top])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(PROFILES), help="Load just one model.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-version-mismatch", action="store_true", help="Warn instead of stopping on version drift.")
    parser.add_argument("--question", default=SMOKE_QUESTION)
    args = parser.parse_args()
    print("versions:", installed_versions())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(), "| compute capability", torch.cuda.get_device_capability())
    names = [args.only] if args.only else ["gemma", "ministral"]
    for name in names:
        lm = load(name, device=args.device, local_files_only=args.local_files_only,
                  strict_versions=not args.allow_version_mismatch)
        print(f"\n[{name}] checkpoint: {lm.checkpoint_dir} | revision verified: {lm.revision_verified}")
        print(f"[{name}] layers {lm.n_layers}, hidden {lm.hidden_size}, "
              f"stop tokens {({i: lm.tokenizer.convert_ids_to_tokens(i) for i in sorted(lm.stop_ids)})}")
        ids = prompt_ids(lm, args.question)
        print(f"[{name}] prompt: {lm.tokenizer.decode(ids)!r}")
        for k, v in self_check(lm, ids).items():
            print(f"[{name}] {k}: {v}")
        if torch.cuda.is_available():
            print(f"[{name}] GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print("\nOK: models loaded and validated.")


if __name__ == "__main__":
    main()
