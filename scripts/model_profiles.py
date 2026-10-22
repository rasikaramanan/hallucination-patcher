"""Pinned, unquantized checkpoints supported by the experimental protocol."""

QWEN_ID = "Qwen/Qwen3.5-0.8B"
GEMMA_ID = "google/gemma-3-1b-it"
PROFILES = {
    QWEN_ID: {
        "model_id": QWEN_ID, "label": "Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "model_type": "qwen3_5", "num_hidden_layers": 24, "hidden_size": 1024,
        "chat_template_sha256": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
        "enable_thinking": False, "backends": ("mlx", "cuda"),
        "layer_types": ["full_attention" if i % 4 == 0 else "linear_attention" for i in range(1, 25)],
    },
    GEMMA_ID: {
        "model_id": GEMMA_ID, "label": "Gemma 3 1B IT",
        "revision": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
        "model_type": "gemma3_text", "num_hidden_layers": 26, "hidden_size": 1152,
        "chat_template_sha256": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
        "enable_thinking": None, "backends": ("cuda",),
        "layer_types": ["full_attention" if i % 6 == 0 else "sliding_attention" for i in range(1, 27)],
    },
}


def model_profile(model_id=QWEN_ID):
    if model_id not in PROFILES:
        raise ValueError(f"Unsupported model: {model_id}; choose one of {list(PROFILES)}")
    return PROFILES[model_id]


def architecture(manifest):
    """Read new metadata, or the pinned profile for legacy published artifacts."""
    profile = model_profile(manifest.get("model_id", QWEN_ID))
    return {name: manifest.get(name, profile[name])
            for name in ("num_hidden_layers", "hidden_size", "layer_types")}
