"""CPU-only (stdlib) config + weight-key contract for PLE-free LFM3 hybrid checkpoints (e.g. voltron-1.3-mini).

No mlx import here. Everything the bench, the model, and the tests need to know about the checkpoint
shape lives in this frozen dataclass, parsed from `config.json`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional

REVISION = "e764b6c240fceba808c7e6226441f7cc52b5c047"
BF16 = 2
BATCH_LADDER = (1, 8, 16, 32, 64)


@dataclass(frozen=True)
class Lfm3Config:
    hidden: int
    ff: int
    vocab: int
    heads: int
    kv_heads: int
    head_dim: int
    conv_k: int
    window: int
    eps: float
    layer_types: tuple
    tie_word_embeddings: bool
    rope: dict  # layer_type -> {"theta": float, "partial": float}

    @property
    def n_layers(self) -> int:
        return len(self.layer_types)

    def cache_bits(self, bits=None, kv_bits_by_layer: dict[int, int] | None = None) -> tuple:
        """Absolute layer indices. None keeps unquantized state; only full attention packs."""
        if bits is not None and (type(bits) is not int or bits not in (4, 8)):
            raise ValueError('invalid default KV bits')
        plan = [bits if t == 'full_attention' else None for t in self.layer_types]
        if kv_bits_by_layer is not None:
            if not isinstance(kv_bits_by_layer, dict):
                raise ValueError('expected layer dictionary')
            for i, width in kv_bits_by_layer.items():
                if (type(i) is not int or not 0 <= i < self.n_layers
                        or self.layer_types[i] != 'full_attention'
                        or type(width) is not int or width not in (4, 8)):
                    raise ValueError('expected a full attention layer and 4 or 8 bits')
                plan[i] = width
        return tuple(plan)

    def count(self, kind: str) -> int:
        return sum(1 for t in self.layer_types if t == kind)

    @property
    def attn_ids(self) -> tuple:
        return tuple(i for i, t in enumerate(self.layer_types) if t != "conv")

    @property
    def conv_ids(self) -> tuple:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "conv")

    def rope_angles(self, layer_type: str) -> int:
        """Number of rotated frequency pairs (the rest of head_dim//2 gets inv_freq=0, i.e. identity)."""
        return int(self.rope[layer_type]["partial"] * self.head_dim) // 2

    # -- state accounting (matches engram.mlx.state.HybridStateLayout) --------------------------------
    def conv_bytes(self) -> int:
        return self.count("conv") * (self.conv_k - 1) * self.hidden * BF16

    def kv_bytes(self, context_len: int) -> int:
        per_tok = 2 * self.kv_heads * self.head_dim * BF16
        total = 0
        for t in self.layer_types:
            if t == "full_attention":
                total += per_tok * context_len
            elif t == "sliding_attention":
                total += per_tok * min(context_len, self.window)
        return total

    def batch_state_bytes(self, batch: int, context_len: int) -> int:
        return batch * (self.conv_bytes() + self.kv_bytes(context_len))

    def engram_layout_kwargs(self) -> dict:
        """Field values for engram.prefix_cache.HybridLayout (constructed by the caller; this module stays stdlib)."""
        return dict(
            layer_types=self.layer_types,
            conv_L_cache=self.conv_k,
            hidden_size=self.hidden,
            num_kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            sliding_window=self.window,
        )


V13Config = Lfm3Config


def parse_config(raw: dict) -> Lfm3Config:
    """Strict parse. Raises ValueError on anything that is not a PLE-free LFM3 hybrid."""
    if raw.get("model_type") != "lfm3":
        raise ValueError(f"model_type {raw.get('model_type')!r} != 'lfm3'")
    ple_keys = sorted(k for k in raw if "ple" in k.lower().replace("sample", "").replace("multiple", ""))
    if ple_keys:
        raise ValueError(f"PLE keys present in config (not a PLE-free checkpoint): {ple_keys}")
    lt = tuple(raw["layer_types"])
    if len(lt) != raw["num_hidden_layers"]:
        raise ValueError("layer_types length != num_hidden_layers")
    bad = set(lt) - {"conv", "sliding_attention", "full_attention"}
    if bad:
        raise ValueError(f"unknown layer types {sorted(bad)}")
    rp = raw["rope_parameters"]
    rope = {
        t: {"theta": float(rp[t]["rope_theta"]), "partial": float(rp[t].get("partial_rotary_factor", 1.0))}
        for t in ("full_attention", "sliding_attention")
    }
    return Lfm3Config(
        hidden=raw["hidden_size"],
        ff=raw["intermediate_size"],
        vocab=raw["vocab_size"],
        heads=raw["num_attention_heads"],
        kv_heads=raw["num_key_value_heads"],
        head_dim=raw["head_dim"],
        conv_k=raw["conv_L_cache"],
        window=raw["sliding_window"],
        eps=float(raw["norm_eps"]),
        layer_types=lt,
        tie_word_embeddings=bool(raw["tie_word_embeddings"]),
        rope=rope,
    )


def load_config(path: str) -> Lfm3Config:
    with open(path, encoding="utf-8") as f:
        return parse_config(json.load(f))


def expected_weight_keys(cfg: Lfm3Config) -> set:
    """Safetensors keys (HF names, `model.` prefix kept) a PLE-free LFM3 checkpoint must have, exactly."""
    ks = {"model.embed_tokens.weight", "model.embedding_norm.weight", "lm_head.weight"}
    if cfg.tie_word_embeddings:
        ks.discard("lm_head.weight")
    for i, t in enumerate(cfg.layer_types):
        p = f"model.layers.{i}."
        for n in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
            ks.add(p + n + ".weight")
        for n in ("w1", "w2", "w3"):
            ks.add(p + f"feed_forward.{n}.weight")
        if t == "conv":
            ks |= {p + "conv.conv.weight", p + "conv.in_proj.weight", p + "conv.out_proj.weight"}
        else:
            a = p + "self_attn."
            ks |= {a + n + ".weight" for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "q_norm", "k_norm")}
    return ks


def check_weight_keys(keys: Iterable[str], cfg: Lfm3Config) -> Optional[str]:
    """None when the key set matches exactly; otherwise a one-line reason (missing / unexpected / PLE)."""
    got, want = set(keys), expected_weight_keys(cfg)
    ple = sorted(k for k in got if ".ple" in k.lower() or "ple_" in k.lower())
    if ple:
        return f"PLE keys present: {ple[:3]}"
    if got - want:
        return f"unexpected keys: {sorted(got - want)[:3]}"
    if want - got:
        return f"missing keys: {sorted(want - got)[:3]}"
    return None
