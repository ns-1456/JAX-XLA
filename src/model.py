"""
Decoder-only transformer from scratch: embed, N layers (pre-norm attention + RoPE, pre-norm SwiGLU), unembed.

Contract:
- init_params(cfg, key) -> param tree (embed, layers, ln_final_scale, unembed).
- forward(params, batch, cfg, *, kernel) -> logits (B, S, vocab); batch is (B, S) int token ids.
  kernel is the attention kernel name ("reference" by default; you plug in flash1/2/3 later).
"""

import jax
import jax.numpy as jnp

from src.config import ModelConfig
from src import attention, rope, ffn


def _rmsnorm(x: jax.Array, scale: jax.Array) -> jax.Array:
    """RMSNorm: x (..., H), scale (H)."""
    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x / rms) * scale


def init_params(cfg: ModelConfig, key: jax.Array) -> dict:
    """Param tree: embed, layers[*](ln1_scale, q_proj, k_proj, v_proj, out_proj, ln2_scale, ffn), ln_final_scale, unembed."""
    k_embed, k_unembed, k_ln_final = jax.random.split(jax.random.fold_in(key, 0), 3)
    H, V, D = cfg.hidden_size, cfg.vocab_size, cfg.head_dim
    nH = cfg.num_heads

    embed = jax.random.normal(k_embed, (V, H)) * 0.02
    unembed = jax.random.normal(k_unembed, (H, V)) * 0.02
    ln_final_scale = jnp.ones(H)

    layers = []
    for i in range(cfg.num_layers):
        layer_key = jax.random.fold_in(key, i + 1)
        k_attn = jax.random.split(jax.random.fold_in(layer_key, 0), 4)
        k_ffn = jax.random.fold_in(layer_key, 1)
        layers.append({
            "ln1_scale": jnp.ones(H),
            "q_proj": jax.random.normal(k_attn[0], (H, nH * D)) * 0.02,
            "k_proj": jax.random.normal(k_attn[1], (H, nH * D)) * 0.02,
            "v_proj": jax.random.normal(k_attn[2], (H, nH * D)) * 0.02,
            "out_proj": jax.random.normal(k_attn[3], (nH * D, H)) * 0.02,
            "ln2_scale": jnp.ones(H),
            "ffn": ffn.init_params(cfg, k_ffn),
        })

    return {"embed": embed, "layers": layers, "ln_final_scale": ln_final_scale, "unembed": unembed}


def forward(
    params: dict,
    batch: jax.Array,
    cfg: ModelConfig,
    *,
    kernel: str = "reference",
) -> jax.Array:
    """Logits (B, S, V). Uses attention kernel `kernel`; default "reference" until you add flash1/2/3."""
    B, S = batch.shape
    H, nH, D = cfg.hidden_size, cfg.num_heads, cfg.head_dim
    x = params["embed"][batch]

    cos, sin = rope.precompute_cos_sin(S, D, x.dtype)

    for layer in params["layers"]:
        residual = x
        x = _rmsnorm(x, layer["ln1_scale"])
        q = (x @ layer["q_proj"]).reshape(B, S, nH, D).transpose(0, 2, 1, 3)
        k = (x @ layer["k_proj"]).reshape(B, S, nH, D).transpose(0, 2, 1, 3)
        v = (x @ layer["v_proj"]).reshape(B, S, nH, D).transpose(0, 2, 1, 3)
        q, k = rope.apply_rope(q, k, cos, sin)
        attn_out = attention.attention(q, k, v, None, kernel=kernel)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, S, nH * D)
        x = residual + (attn_out @ layer["out_proj"])

        residual = x
        x = _rmsnorm(x, layer["ln2_scale"])
        x = residual + ffn.forward(layer["ffn"], x, cfg)

    x = _rmsnorm(x, params["ln_final_scale"])
    return x @ params["unembed"]
