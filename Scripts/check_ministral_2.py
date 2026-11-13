"""Second one-off check for Ministral 3 3B Instruct (BF16), run on the pod.

1. Text-only load: Ministral3ForCausalLM with the checkpoint's language_model.* keys remapped,
   compared weight-by-weight and logit-by-logit with the multimodal class that loaded correctly.
2. Tokenizer: the HF tokenizer as shipped vs fix_mistral_regex=True vs mistral-common (tekken.json,
   Mistral's reference tokenizer) on all 12,000 prompts, rendered with the system-role instruction.

Run: pip install mistral-common   (once), then
     python -I Scripts/check_ministral_2.py 2>&1 | tee check_ministral_2.txt"""
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Ministral3ForCausalLM, Mistral3ForConditionalGeneration

REPO = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "b6d637bef2393152b3da2b2fde72eecdee30557e"
INSTRUCTION = "Answer the trivia question with only the short answer. Do not explain."
ROOT = Path(__file__).resolve().parents[1]

p = Path(snapshot_download(REPO, revision=REVISION,
         allow_patterns=["*.json", "*.jinja", "model-*.safetensors", "tekken.json"]))
assert p.name == REVISION, p

texts = [json.loads(l)["question"] for l in open(ROOT / "data/questions_2000.jsonl", encoding="utf-8")]
texts += [json.loads(l)["question"] for l in open(ROOT / "data/paraphrases_10000.jsonl", encoding="utf-8")]
print("prompts:", len(texts))

# ---------------- 2. tokenizer ----------------
def hf_ids(tok, q):
    msgs = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": q}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.encode(s, add_special_tokens=False)

tok_raw = AutoTokenizer.from_pretrained(p)
tok_fix = AutoTokenizer.from_pretrained(p, fix_mistral_regex=True)
raw = [hf_ids(tok_raw, q) for q in texts]
fix = [hf_ids(tok_fix, q) for q in texts]
print("bos at start:", sum(r[0] == 1 for r in fix), "| double bos:", sum(r[:2] == [1, 1] for r in fix))
print("max prompt tokens (fixed):", max(map(len, fix)))
d = [i for i in range(len(texts)) if raw[i] != fix[i]]
print("shipped vs fix_mistral_regex differ on:", len(d), "prompts")
for i in d[:3]:
    print("  e.g.", repr(texts[i]), "\n    raw:", tok_raw.convert_ids_to_tokens(raw[i])[-12:],
          "\n    fix:", tok_fix.convert_ids_to_tokens(fix[i])[-12:])
try:
    from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(str(p / "tekken.json"))
    ref = [mt.encode_chat_completion(ChatCompletionRequest(messages=[SystemMessage(content=INSTRUCTION),
                                                                     UserMessage(content=q)])).tokens for q in texts]
    print("mistral-common vs shipped differ on:", sum(r != a for r, a in zip(ref, raw)))
    print("mistral-common vs fix_mistral_regex differ on:", sum(r != a for r, a in zip(ref, fix)))
    for i in [i for i in range(len(texts)) if ref[i] != fix[i]][:3]:
        print("  e.g.", repr(texts[i]), "\n    ref:", ref[i][-12:], "\n    fix:", fix[i][-12:])
except Exception as e:
    print("mistral-common check failed:", repr(e)[:300])

# ---------------- 1. text-only load ----------------
mm = Mistral3ForConditionalGeneration.from_pretrained(p, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
tx, info = Ministral3ForCausalLM.from_pretrained(
    p, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True,
    key_mapping={r"^language_model\.model\.": "model.", r"^language_model\.lm_head\.": "lm_head."})
tx = tx.cuda().eval()
print("text-only missing:", sorted(info["missing_keys"]))
print("text-only unexpected (non-vision):",
      sorted(k for k in info["unexpected_keys"] if not k.startswith(("vision_tower", "multi_modal_projector"))))
print("text-only tied:", tx.lm_head.weight.data_ptr() == tx.model.embed_tokens.weight.data_ptr())
ref_sd = mm.model.language_model.state_dict()
bad = [k for k, v in tx.model.state_dict().items() if not torch.equal(v, ref_sd[k])]
print("decoder tensors compared:", len(tx.model.state_dict()), "| differing:", bad[:5])
print("lm_head equal:", torch.equal(tx.lm_head.weight, mm.lm_head.weight))

maxdiff, same_top = 0.0, 0
with torch.inference_mode():
    for i in range(0, len(texts), 600):  # 20 prompts spread over the set
        ids = torch.tensor([fix[i]], device="cuda")
        a, b = mm(input_ids=ids).logits[0, -1].float(), tx(input_ids=ids).logits[0, -1].float()
        maxdiff = max(maxdiff, (a - b).abs().max().item()); same_top += int(a.argmax() == b.argmax())
print("logits max |diff| (20 prompts):", maxdiff, "| same top token:", same_top, "/ 20")
print("text-only memory GB:", round(sum(t.numel() * t.element_size() for t in tx.parameters()) / 1e9, 2))
print("DONE")
