"""
SwiGLU feed-forward from scratch: gate(x) * silu(up(x)) then down_proj.

- init_params(cfg, key) -> gate_proj, up_proj, down_proj.
- forward(params, x, cfg) -> x_out same shape as x (batch, seq, hidden).
"""

import jax
import jax.numpy as jnp

from src.config import ModelConfig


def init_params(cfg: ModelConfig, key: jax.Array) -> dict:
    """SwiGLU params: gate_proj, up_proj, down_proj. Stub: replace with your impl."""
    k1, k2, k3 = jax.random.split(key, 3)
    ffn = cfg.ffn_size
    return {
        "gate_proj": jax.random.normal(k1, (cfg.hidden_size, ffn)) * 0.02,
        "up_proj": jax.random.normal(k2, (cfg.hidden_size, ffn)) * 0.02,
        "down_proj": jax.random.normal(k3, (ffn, cfg.hidden_size)) * 0.02,
    }


def forward(params: dict, x: jnp.ndarray, cfg: ModelConfig) -> jnp.ndarray:
    """SwiGLU: gate(x) * silu(up(x)) then down. Stub: replace with your impl."""
    gate = jnp.dot(x, params["gate_proj"])
    up = jnp.dot(x, params["up_proj"])
    return jnp.dot(jax.nn.silu(gate) * up, params["down_proj"])
