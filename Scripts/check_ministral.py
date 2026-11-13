"""One-off check of the Ministral 3 3B Instruct (BF16) checkpoint before any code is adapted.
Prints revision, gating, text config, template hash, rendered prompt, stop IDs, and which load
path works. Run on the pod: python -I Scripts/check_ministral.py | tee check_ministral.txt"""
import hashlib, importlib.metadata as md, json
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

REPO = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
INSTRUCTION = "Answer the trivia question with only the short answer. Do not explain."
QUESTION = "Who wrote Hamlet?"

print("versions:", {k: md.version(k) for k in ("torch", "transformers", "huggingface-hub")})
print("device:", torch.cuda.get_device_name(0))
info = HfApi().model_info(REPO)
print("sha:", info.sha, "| gated:", info.gated)
p = Path(snapshot_download(REPO, revision=info.sha,
         allow_patterns=["*.json", "*.jinja", "model-*.safetensors"]))
print("snapshot:", p)

cfg = AutoConfig.from_pretrained(p)
tc = cfg.text_config
print("arch:", cfg.architectures, "| text config:", type(tc).__name__)
print("layers:", tc.num_hidden_layers, "| hidden:", tc.hidden_size,
      "| tied (top/text):", getattr(cfg, "tie_word_embeddings", None), getattr(tc, "tie_word_embeddings", None),
      "| softcap:", getattr(tc, "final_logit_softcapping", None),
      "| sliding:", getattr(tc, "sliding_window", None), "| layer_types:", getattr(tc, "layer_types", None))
print("rope:", getattr(tc, "rope_parameters", None))
print("generation_config:", json.loads((p / "generation_config.json").read_text()))

tok = AutoTokenizer.from_pretrained(p)
print("tokenizer:", type(tok).__name__, "| eos:", tok.eos_token, tok.eos_token_id, "| bos:", tok.bos_token_id)
t = (p / "chat_template.jinja").read_text(encoding="utf-8")
print("chat_template sha256:", hashlib.sha256(t.encode()).hexdigest())
for name, msgs in {
    "a_system_role": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": QUESTION}],
    "b_in_user_turn": [{"role": "user", "content": INSTRUCTION + "\n\n" + QUESTION}],
}.items():
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print(f"rendered[{name}] ({len(s)} chars): {s[:400]!r}")

from transformers import Mistral3ForConditionalGeneration
m = Mistral3ForConditionalGeneration.from_pretrained(p, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
lm = m.model.language_model
print("decoder:", type(lm).__name__, "| n layers:", len(lm.layers),
      "| lm_head tied:", m.lm_head.weight.data_ptr() == lm.embed_tokens.weight.data_ptr(),
      "| layer class:", type(lm.layers[0]).__name__)
msgs = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": QUESTION}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
print("prompt ids (first 12):", ids[0, :12].tolist(), "| len:", ids.shape[1])
with torch.no_grad():
    out = m.generate(ids, max_new_tokens=20, do_sample=False)
print("greedy:", repr(tok.decode(out[0, ids.shape[1]:])), "| ids:", out[0, ids.shape[1]:].tolist())
print("memory GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
del m; torch.cuda.empty_cache()

try:
    from transformers import Ministral3ForCausalLM
    c, li = Ministral3ForCausalLM.from_pretrained(p, dtype=torch.bfloat16, output_loading_info=True)
    print("Ministral3ForCausalLM loading info:", {k: (len(v), sorted(v)[:5]) for k, v in li.items()})
except Exception as e:
    print("Ministral3ForCausalLM failed:", repr(e)[:400])
print("DONE")
