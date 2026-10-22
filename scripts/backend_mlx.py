"""MLX: original BF16 weights, prefix prefill, then one-token execution."""
import copy
import platform
import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.sample_utils import make_sampler
from common import require, validate_model
from model_profiles import model_profile


class Backend:
    name = "mlx"
    execution = "MLX-LM streamer; prefix prefill then cached single-token blocks; native BF16 greedy log-softmax; BF16 projection and float32 probability readout"

    def __init__(self, path):
        validate_model(path)
        self.profile = model_profile()
        self.n_layers = self.profile["num_hidden_layers"]
        self.hidden_size = self.profile["hidden_size"]
        require(mx.metal.is_available(), "MLX requires Apple Silicon with Metal access.")
        mx.set_default_device(mx.gpu)
        mx.random.seed(42)
        self.model, self.tokenizer = load(str(path))
        self.model.eval()
        self.backbone = self.model.language_model.model
        require(self.backbone.embed_tokens.weight.dtype == mx.bfloat16, "Checkpoint must remain BF16.")
        self.block_types = ["linear_attention" if l.is_linear else "full_attention" for l in self.backbone.layers]
        self.eos = set(self.tokenizer.eos_token_ids)

    def hardware(self):
        return {"platform": platform.platform(), "architecture": platform.machine(), "device": str(mx.default_device())}

    def precision(self):
        from collections import Counter
        from mlx.utils import tree_flatten
        return dict(Counter(str(v.dtype) for _, v in tree_flatten(self.model.parameters())))

    def readout(self, state):
        text = self.model.language_model
        normalized = text.model.norm(state)
        return text.model.embed_tokens.as_linear(normalized) if text.args.tie_word_embeddings else text.lm_head(normalized)

    def forward(self, ids, cache):
        z = self.model(mx.array([ids]), cache=cache)
        mx.eval(z, [c.state for c in cache])
        return z

    def baseline(self, prompt, prefix=()):
        cache = self.model.make_cache()
        self.forward(prompt[:-1], cache)
        if prefix:
            for token in [prompt[-1], *prefix[:-1]]:
                self.forward([token], cache)
        token = prefix[-1] if prefix else prompt[-1]
        current = copy.deepcopy(cache)
        h = self.backbone.embed_tokens(mx.array([[token]]))
        fa = create_attention_mask(h, current[self.backbone.fa_idx])
        ssm = create_ssm_mask(h, current[self.backbone.ssm_idx])
        states = []
        for block, c in zip(self.backbone.layers, current):
            h = block(h, mask=ssm if block.is_linear else fa, cache=c)
            mx.eval(h)
            states.append(h)
        logits = self.readout(states[-1])
        standard = self.forward([token], copy.deepcopy(cache))
        require(self.error(logits, standard) == 0, "Captured final logits differ from ordinary cached execution.")
        require(all(s.dtype == mx.bfloat16 for s in states), "Captured residual dtype must remain BF16.")
        from mlx.utils import tree_flatten
        cache_dtypes = sorted({str(v.dtype) for _, v in tree_flatten([c.state for c in current]) if hasattr(v, "dtype")})
        return {"cache": cache, "token": token, "states": states, "logits": logits, "cache_dtypes": cache_dtypes}

    def mix_residual(self, target, donor, indices):
        if not indices:
            return target
        if len(indices) == 1024:
            return donor
        t = np.array(target.astype(mx.float32))
        d = np.array(donor.astype(mx.float32))
        t[0, 0, np.asarray(indices, dtype=np.int64)] = d[0, 0, np.asarray(indices, dtype=np.int64)]
        return mx.array(t).astype(mx.bfloat16)

    def suffix(self, base, state, layer):
        cache = copy.deepcopy(base["cache"])
        h = state
        fa = create_attention_mask(h, cache[self.backbone.fa_idx])
        ssm = create_ssm_mask(h, cache[self.backbone.ssm_idx])
        for block, c in zip(self.backbone.layers[layer:], cache[layer:]):
            h = block(h, mask=ssm if block.is_linear else fa, cache=c)
        z = self.readout(h)
        mx.eval(z)
        return z

    def full_patch(self, base, state, layer):
        cache = copy.deepcopy(base["cache"])
        h = self.backbone.embed_tokens(mx.array([[base["token"]]]))
        fa = create_attention_mask(h, cache[self.backbone.fa_idx])
        ssm = create_ssm_mask(h, cache[self.backbone.ssm_idx])
        for i, (block, c) in enumerate(zip(self.backbone.layers, cache), 1):
            h = block(h, mask=ssm if block.is_linear else fa, cache=c)
            if i == layer:
                require(h.shape == state.shape == (1, 1, 1024), "Patch exactly one residual vector.")
                h = state
        z = self.readout(h)
        mx.eval(z, [c.state for c in cache])
        return z, cache

    def greedy(self, logits):
        lp = logits - mx.logsumexp(logits, keepdims=True)
        token = int(mx.argmax(lp).item())
        return token, float(lp[0, 0, token].item())

    def distribution(self, logits):
        z = logits[0, 0].astype(mx.float32)
        lp = z - mx.logsumexp(z)
        mx.eval(z, lp)
        return np.array(z), np.array(lp)

    def pair_probabilities(self, logits, good, bad):
        z = logits[0, 0].astype(mx.float32)
        lp = z - mx.logsumexp(z)
        return float(mx.exp(lp[good]).item()), float(mx.exp(lp[bad]).item())

    def error(self, a, b):
        return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())

    def to_numpy(self, state):
        return np.array(state.astype(mx.float32))[0, 0]

    def from_numpy(self, state):
        return mx.array(state[None, None, :]).astype(mx.bfloat16)

    def generate(self, ids):
        pieces, tokens, logprobs = [], [], []
        for r in stream_generate(self.model, self.tokenizer, ids, max_tokens=48, sampler=make_sampler(temp=0)):
            pieces.append(r.text)
            tokens.append(r.token)
            logprobs.append(float(r.logprobs[r.token].item()))
        return {"generated_text": "".join(pieces), "generated_token_ids": tokens,
                "generated_token_logprobs": logprobs, "finish_reason": r.finish_reason,
                "generation_tokens": r.generation_tokens, "at_token_limit": r.generation_tokens >= 48}

    def continue_answer(self, logits, cache, prefix):
        ids = list(prefix)
        stopped = False
        for _ in range(24):
            token, _ = self.greedy(logits)
            if token in self.eos:
                stopped = True
                break
            ids.append(token)
            logits = self.forward([token], cache)
        return {"text": self.tokenizer.decode(ids).strip(), "token_ids": ids,
                "stopped_at_eos": stopped, "max_new_tokens_after_patch": 24}

    def clear(self):
        mx.clear_cache()

    def unchanged_logits(self, base):
        return self.forward([base["token"]], copy.deepcopy(base["cache"]))
