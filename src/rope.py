"""
RoPE (Rotary Position Embeddings) from scratch.

- precompute_cos_sin(seq_len, head_dim, dtype, base) -> (cos, sin) for positions [0..seq_len-1].
- apply_rope(q, k, cos, sin) -> (q_rot, k_rot); q,k (B, H, S, D); cos, sin (S, D).
"""

import jax.numpy as jnp


def precompute_cos_sin(
    seq_len: int,
    head_dim: int,
    dtype: jnp.dtype = jnp.float32,
    base: float = 10000.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """(cos, sin) shape (seq_len, head_dim). inv_freq = base^(-2i/d) for i in [0, head_dim/2)."""
    inv_freq = 1.0 / (base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)
    cos = jnp.cos(freqs).astype(dtype)
    sin = jnp.sin(freqs).astype(dtype)
    cos = jnp.repeat(cos, 2, axis=-1)
    sin = jnp.repeat(sin, 2, axis=-1)
    return cos, sin


def apply_rope(
    q: jnp.ndarray,
    k: jnp.ndarray,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Rotate q and k by position: for each pair (x0,x1), (x0*cos - x1*sin, x0*sin + x1*cos)."""
    def rotate(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c = cos[..., 0::2]
        s = sin[..., 0::2]
        return jnp.stack([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(x.shape)
    return rotate(q), rotate(k)
