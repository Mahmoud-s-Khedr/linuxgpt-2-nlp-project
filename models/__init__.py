"""
GPT-2 model registry and size presets for LinuxGPT-2 (base pretraining).
"""

from dataclasses import dataclass

from .gpt2 import GPT2, GPT2Config


@dataclass
class PresetSpec:
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int


# Presets tuned for vocab_size=16384 (custom Linux BPE tokenizer)
PRESETS: dict[str, PresetSpec] = {
    # Tiny (~1.5M params) — instant local CPU sanity checks & debugging
    "tiny": PresetSpec(n_layer=4, n_head=4, n_embd=128, block_size=256),
    # Small (~18M params) — fast Colab iteration
    "15m": PresetSpec(n_layer=6, n_head=6, n_embd=384, block_size=512),
    # Medium (~45-50M params) — fast laptop CPU inference + solid pretraining
    "50m": PresetSpec(n_layer=10, n_head=8, n_embd=512, block_size=1024),
    # Large (~115-124M params) — larger scratch model on Colab A100
    "124m": PresetSpec(n_layer=12, n_head=12, n_embd=768, block_size=1024),
}


def build_model(
    preset: str = "50m",
    vocab_size: int = 16384,
    dropout: float = 0.0,
    block_size: int | None = None,
) -> GPT2:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS.keys())}")
    spec = PRESETS[preset]
    cfg = GPT2Config(
        vocab_size=vocab_size,
        block_size=block_size if block_size is not None else spec.block_size,
        n_layer=spec.n_layer,
        n_head=spec.n_head,
        n_embd=spec.n_embd,
        dropout=dropout,
        bias=True,
    )
    return GPT2(cfg)


__all__ = ["GPT2", "GPT2Config", "PRESETS", "PresetSpec", "build_model"]
