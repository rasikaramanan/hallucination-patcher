"""Load a revision-pinned causal LM and tokenizer for activation experiments."""

from dataclasses import dataclass
from typing import Any
import os

# Edit these defaults here, or override them in CausalModelLoader(...).
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
USE_COLAB_HF_SECRET = False
HF_TOKEN = os.environ.get("HF_TOKEN")


def _resolve_token(explicit_token: str | None, use_colab_hf_secret: bool):
    if explicit_token is not None:
        return explicit_token
    if use_colab_hf_secret:
        try:
            from google.colab import userdata
        except ImportError as exc:
            raise RuntimeError("Colab Secrets are unavailable; set USE_COLAB_HF_SECRET=False on Runpod") from exc
        return userdata.get("HF_TOKEN")
    return HF_TOKEN if HF_TOKEN is not None else os.environ.get("HF_TOKEN")


@dataclass
class ModelBundle:
    model: Any
    tokenizer: Any
    config: Any
    model_id: str
    revision: str
    dtype: Any
    device: Any


class CausalModelLoader:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        token: str | None = None,
        use_colab_hf_secret: bool = USE_COLAB_HF_SECRET,
        revision: str | None = None,
        require_cuda: bool = True,
    ):
        if not model_id.strip() or model_id.startswith(("http://", "https://")):
            raise ValueError("model_id must be a Hugging Face repository ID")
        self.model_id = model_id
        self.token = _resolve_token(token, use_colab_hf_secret)
        self.revision = revision
        self.require_cuda = require_cuda

    def load(self) -> ModelBundle:
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if self.require_cuda and not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this run")
        info = HfApi().model_info(self.model_id, token=self.token)
        if info.gated and not self.token:
            raise RuntimeError(f"{self.model_id} is gated; provide HF_TOKEN after access")
        revision = self.revision or info.sha
        config = AutoConfig.from_pretrained(
            self.model_id, revision=revision, token=self.token, trust_remote_code=False
        )
        if config.is_encoder_decoder:
            raise ValueError("This pipeline needs a decoder-only causal LM")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=revision, token=self.token, trust_remote_code=False
        )
        dtype = (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            revision=revision,
            token=self.token,
            trust_remote_code=False,
            dtype=dtype,
            device_map="auto" if self.require_cuda else None,
        ).eval()
        device = model.get_input_embeddings().weight.device
        if self.require_cuda and device.type != "cuda":
            raise RuntimeError("The model's input embeddings are not on CUDA")
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer has neither a pad token nor an EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        return ModelBundle(model, tokenizer, config, self.model_id, revision, dtype, device)
