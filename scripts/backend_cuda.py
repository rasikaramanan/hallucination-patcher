"""CUDA: native Qwen/Gemma caches and post-complete-block residual hooks."""
import copy
import os
import platform
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from transformers import AutoTokenizer, Gemma3ForCausalLM, Qwen3_5ForConditionalGeneration
from common import read_json, require, validate_model
from model_profiles import model_profile, QWEN_ID


class Backend:
    name = "cuda"
    execution = "PyTorch eager attention and reference recurrent operators; prefix prefill then cached single-token blocks; native BF16 greedy log-softmax; BF16 projection and float32 probability readout"

    def __init__(self, path):
        cfg = validate_model(path)
        self.profile = model_profile(read_json(path / "download_manifest.json")["model_id"])
        self.n_layers = self.profile["num_hidden_layers"]
        self.hidden_size = self.profile["hidden_size"]
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 support is required.")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # The locked environment has no optional convolution/FLA packages.
        # Keep the reference operators rather than requesting Hub kernels.
        import importlib.util
        require(all(importlib.util.find_spec(p) is None for p in ["causal_conv1d", "fla"]),
                "Use the clean locked CUDA environment without optional convolution/FLA packages.")
        qwen = self.profile["model_id"] == QWEN_ID
        model_class = Qwen3_5ForConditionalGeneration if qwen else Gemma3ForCausalLM
        self.model = model_class.from_pretrained(
            str(path), dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
            trust_remote_code=False, use_kernels=False).to("cuda").eval()
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.backbone = self.model.model.language_model if qwen else self.model.model
        if not qwen:
            self.execution = "PyTorch Gemma3 native sliding/full attention and caches; eager attention; prefix prefill then cached single-token blocks; native BF16 greedy log-softmax; BF16 projection and float32 probability readout"
        require(self.backbone.embed_tokens.weight.dtype == torch.bfloat16, "Checkpoint must remain BF16.")
        require(self.model.lm_head.weight.data_ptr() == self.backbone.embed_tokens.weight.data_ptr(), "Expected tied unembedding.")
        self.block_types = list(self.profile["layer_types"])
        require(len(self.backbone.layers) == self.n_layers, "Unexpected layer count.")
        if not qwen:
            require(list(self.model.config.layer_types) == self.block_types, "Unexpected Gemma block order.")
        # Match MLX-LM's explicit top-level/generation-config stop IDs plus the
        # tokenizer EOS. Do not inherit an extra text-config default from HF.
        stop_ids = cfg.get("eos_token_id", [])
        if (path / "generation_config.json").exists():
            stop_ids = read_json(path / "generation_config.json").get("eos_token_id", stop_ids)
        self.eos = set(stop_ids if isinstance(stop_ids, list) else [stop_ids])
        self.eos.add(self.tokenizer.eos_token_id)

    def hardware(self):
        return {"platform": platform.platform(), "architecture": platform.machine(),
                "device": torch.cuda.get_device_name(), "cuda_runtime": torch.version.cuda,
                "compute_capability": list(torch.cuda.get_device_capability())}

    def precision(self):
        from collections import Counter
        return dict(Counter(str(p.dtype) for p in self.model.parameters()))

    @torch.inference_mode()
    def readout(self, state):
        return self.model.lm_head(self.backbone.norm(state))

    @torch.inference_mode()
    def forward(self, ids, cache):
        out = self.model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache,
                         use_cache=True, logits_to_keep=1)
        return out.logits, out.past_key_values

    @torch.inference_mode()
    def _step(self, token, cache, capture=False, patch=None):
        states, hooks = [], []
        def hook(number):
            def apply(module, args, out):
                state = out[0] if isinstance(out, tuple) else out
                require(isinstance(state, torch.Tensor) and tuple(state.shape) == (1, 1, self.hidden_size), "Unexpected complete-block output.")
                if patch is not None and number == patch[0]:
                    require(tuple(patch[1].shape) == (1, 1, self.hidden_size), "Patch exactly one residual vector.")
                    state = patch[1].clone()
                if capture:
                    states.append(state.clone())
                return (state, *out[1:]) if isinstance(out, tuple) else state
            return apply
        try:
            for i, layer in enumerate(self.backbone.layers, 1):
                hooks.append(layer.register_forward_hook(hook(i)))
            z, updated = self.forward([token], cache)
        finally:
            for handle in hooks:
                handle.remove()
        return z, updated, states

    def baseline(self, prompt, prefix=()):
        _, cache = self.forward(prompt[:-1], None)
        if prefix:
            for token in [prompt[-1], *prefix[:-1]]:
                _, cache = self.forward([token], cache)
        token = prefix[-1] if prefix else prompt[-1]
        logits, _, states = self._step(token, copy.deepcopy(cache), capture=True)
        standard, _ = self.forward([token], copy.deepcopy(cache))
        require(len(states) == self.n_layers and self.error(logits, standard) == 0, "Capture changes ordinary cached execution.")
        require(self.error(self.readout(states[-1]), standard) == 0, "Final normalization/unembedding mismatch.")
        require(all(s.dtype == torch.bfloat16 for s in states), "Captured residual dtype must remain BF16.")
        dtypes = set()
        for layer in cache.layers:
            for attr in ["keys", "values", "conv_states", "recurrent_states"]:
                value = getattr(layer, attr, None)
                values = value.values() if isinstance(value, dict) else value if isinstance(value, (tuple, list)) else [value]
                dtypes.update(str(v.dtype) for v in values if isinstance(v, torch.Tensor))
        return {"cache": cache, "token": token, "states": states, "logits": logits, "cache_dtypes": sorted(dtypes)}

    def mix_residual(self, target, donor, indices):
        if not indices:
            return target.clone()
        if len(indices) == self.hidden_size:
            return donor.clone()
        out = target.clone()
        idx = torch.tensor(indices, device=out.device, dtype=torch.long)
        out[0, 0, idx] = donor[0, 0, idx]
        return out

    def full_patch(self, base, state, layer):
        z, cache, _ = self._step(base["token"], copy.deepcopy(base["cache"]), patch=(layer, state))
        return z, cache

    def suffix(self, base, state, layer):
        # Use the ordinary complete forward path. Earlier target blocks still
        # execute, then the hook replaces only this current-token residual.
        return self.full_patch(base, state, layer)[0]

    def greedy(self, logits):
        lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        token = int(torch.argmax(lp[0, 0]).item())
        return token, float(lp[0, 0, token].item())

    def distribution(self, logits):
        z = logits[0, 0].float()
        lp = z - torch.logsumexp(z, dim=-1)
        return z.cpu().numpy(), lp.cpu().numpy()

    def pair_probabilities(self, logits, good, bad):
        z = logits[0, 0].float()
        lp = z - torch.logsumexp(z, dim=-1)
        return float(torch.exp(lp[good]).item()), float(torch.exp(lp[bad]).item())

    def error(self, a, b):
        return float((a.float() - b.float()).abs().max().item())

    def to_numpy(self, state):
        return state[0, 0].float().cpu().numpy()

    def from_numpy(self, state):
        return torch.tensor(state[None, None, :], dtype=torch.bfloat16, device="cuda")

    def generate(self, ids):
        _, cache = self.forward(ids[:-1], None)
        logits, cache = self.forward(ids[-1:], cache)
        tokens, logprobs = [], []
        finish = "length"
        for _ in range(48):
            token, lp = self.greedy(logits)
            tokens.append(token)
            logprobs.append(lp)
            if token in self.eos:
                finish = "stop"
                break
            if len(tokens) < 48:
                logits, cache = self.forward([token], cache)
        return {"generated_text": self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "generated_token_ids": tokens, "generated_token_logprobs": logprobs,
                "finish_reason": finish, "generation_tokens": len(tokens), "at_token_limit": len(tokens) >= 48}

    def continue_answer(self, logits, cache, prefix):
        ids = list(prefix)
        stopped = False
        for _ in range(24):
            token, _ = self.greedy(logits)
            if token in self.eos:
                stopped = True
                break
            ids.append(token)
            logits, cache = self.forward([token], cache)
        return {"text": self.tokenizer.decode(ids, clean_up_tokenization_spaces=False).strip(), "token_ids": ids,
                "stopped_at_eos": stopped, "max_new_tokens_after_patch": 24}

    def unchanged_logits(self, base):
        return self.forward([base["token"]], copy.deepcopy(base["cache"]))[0]

    def clear(self):
        torch.cuda.empty_cache()
