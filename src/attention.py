"""
Attention kernels: reference (dense) and FlashAttention 1/2/3.

- reference: dense causal attention (baseline).
- flash1: FlashAttention-1 Algorithm 2 (forward) + Algorithm 4 (backward); Br=64, Bc=128.
- flash2: FlashAttention-2 Algorithm 1 (forward) + Algorithm 2 (backward); Br=128, Bc=256.
- flash3: FlashAttention-3 (Alg 1–4): same block recurrence as FA2; Alg 1/2/4 = producer-consumer/pipelined
  forward, Alg 3 = backward with D=rowsum(dO◦O) preprocessing; in JAX we use the same math as FA2.
- flash_sparse: Block-sparse forward (Alg 5 causal block mask); backward via autodiff.

Use: attention(q, k, v, mask, kernel="reference" | "flash1" | "flash2" | "flash3" | "flash_sparse")
"""

import jax
import jax.numpy as jnp


def attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array | None,
    *,
    kernel: str = "reference",
) -> jax.Array:
    """Causal multi-head attention. q,k,v (B, H, S, D); mask (S, S) or None. Returns (B, H, S, D)."""
    kernels = {"reference": reference, "flash1": flash1, "flash2": flash2, "flash3": flash3, "flash_sparse": flash_sparse}
    return kernels[kernel](q, k, v, mask)


def reference(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Simple causal dot-product attention; no tiling."""
    B, H, S, D = q.shape
    scale = D**-0.5
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if mask is not None:
        scores = jnp.where(mask, scores, jnp.full_like(scores, -1e9))
    causal = jnp.tril(jnp.ones((S, S)))
    scores = jnp.where(causal, scores, jnp.full_like(scores, -1e9))
    weights = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights, v)


# ---------- FlashAttention Algorithm 2 (forward) and Algorithm 4 (backward) ----------
# τ = 1/sqrt(d), Br = query block size, Bc = key/value block size. Causal mask applied per block.

def _causal_block_mask(i: int, j: int, Br: int, Bc: int, br: int, bc: int) -> jax.Array:
    """Valid[q,k] = (i*Br+q >= j*Bc+k). Shape (br, bc)."""
    q_pos = i * Br + jnp.arange(br, dtype=jnp.int32)
    k_pos = j * Bc + jnp.arange(bc, dtype=jnp.int32)
    return q_pos[:, None] >= k_pos[None, :]


def _flash_forward_single(
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    Br: int,
    Bc: int,
    scale: float,
    p_drop: float,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Algorithm 2: one head. Q,K,V (S,D). Returns O (S,D), ℓ (S), m (S), key (for backward)."""
    S, D = Q.shape
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    S_pad = max(Tr * Br, Tc * Bc)
    Q_pad = jnp.zeros((S_pad, D), dtype=Q.dtype).at[:S].set(Q)
    K_pad = jnp.zeros((S_pad, D), dtype=K.dtype).at[:S].set(K)
    V_pad = jnp.zeros((S_pad, D), dtype=V.dtype).at[:S].set(V)

    O = jnp.zeros((S_pad, D), dtype=Q.dtype)
    ell = jnp.zeros(S_pad, dtype=Q.dtype)
    m = jnp.full(S_pad, -1e9, dtype=Q.dtype)

    def body_j(j, carry):
        O_c, ell_c, m_c, key_c = carry
        K_j = K_pad[j * Bc : (j + 1) * Bc]
        V_j = V_pad[j * Bc : (j + 1) * Bc]
        bc = K_j.shape[0]

        def body_i(i, carry_inner):
            O_c, ell_c, m_c, key_c = carry_inner
            Q_i = Q_pad[i * Br : (i + 1) * Br]
            O_blk = O_c[i * Br : (i + 1) * Br]
            ell_blk = ell_c[i * Br : (i + 1) * Br]
            m_blk = m_c[i * Br : (i + 1) * Br]
            br = Q_i.shape[0]

            S_ij = scale * (Q_i @ K_j.T)
            causal = _causal_block_mask(i, j, Br, Bc, br, bc)
            S_masked = jnp.where(causal, S_ij, jnp.full_like(S_ij, -1e9))

            m_ij = jnp.max(S_masked, axis=1)
            P_ij = jnp.exp(S_masked - m_ij[:, None])
            ell_ij = jnp.sum(P_ij, axis=1)

            m_new = jnp.maximum(m_blk, m_ij)
            ell_new = jnp.exp(m_blk - m_new) * ell_blk + jnp.exp(m_ij - m_new) * ell_ij

            key_c, subkey = jax.random.split(key_c)
            P_drop = jax.lax.cond(
                p_drop > 0,
                lambda: jax.random.bernoulli(subkey, 1 - p_drop, P_ij.shape).astype(P_ij.dtype) * P_ij / (1 - p_drop),
                lambda: P_ij,
            )
            O_blk_new = (jnp.exp(m_blk - m_new)[:, None] * O_blk + jnp.exp(m_ij - m_new)[:, None] * (P_drop @ V_j)) / ell_new[:, None]

            O_c = O_c.at[i * Br : i * Br + br].set(O_blk_new)
            ell_c = ell_c.at[i * Br : i * Br + br].set(ell_new)
            m_c = m_c.at[i * Br : i * Br + br].set(m_new)
            return (O_c, ell_c, m_c, key_c)

        O_c, ell_c, m_c, key_c = jax.lax.fori_loop(0, Tr, body_i, (O_c, ell_c, m_c, key_c))
        return (O_c, ell_c, m_c, key_c)

    O, ell, m, key = jax.lax.fori_loop(0, Tc, body_j, (O, ell, m, key))
    return O[:S], ell[:S], m[:S], key


def _flash_backward_single(
    dO: jax.Array,
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    O: jax.Array,
    ell: jax.Array,
    m: jax.Array,
    Br: int,
    Bc: int,
    scale: float,
    p_drop: float,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Algorithm 4: one head. Returns dQ, dK, dV (S, D)."""
    S, D = Q.shape
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    S_pad = max(Tr * Br, Tc * Bc)
    Q_pad = jnp.zeros((S_pad, D)).at[:S].set(Q)
    K_pad = jnp.zeros((S_pad, D)).at[:S].set(K)
    V_pad = jnp.zeros((S_pad, D)).at[:S].set(V)
    O_pad = jnp.zeros((S_pad, D)).at[:S].set(O)
    dO_pad = jnp.zeros((S_pad, D)).at[:S].set(dO)
    ell_pad = jnp.zeros(S_pad).at[:S].set(ell)
    m_pad = jnp.full(S_pad, -1e9).at[:S].set(m)

    dQ = jnp.zeros((S_pad, D))
    dK = jnp.zeros((S_pad, D))
    dV = jnp.zeros((S_pad, D))

    def body_j(j, carry):
        dQ_c, dK_c, dV_c, key_c = carry
        K_j = K_pad[j * Bc : (j + 1) * Bc]
        V_j = V_pad[j * Bc : (j + 1) * Bc]
        bc = K_j.shape[0]
        dK_j = jnp.zeros_like(K_j)
        dV_j = jnp.zeros_like(V_j)

        def body_i(i, carry_inner):
            dQ_c_i, dK_j_i, dV_j_i, key_i = carry_inner
            Q_i = Q_pad[i * Br : (i + 1) * Br]
            O_i = O_pad[i * Br : (i + 1) * Br]
            dO_i = dO_pad[i * Br : (i + 1) * Br]
            dQ_i = dQ_c_i[i * Br : (i + 1) * Br]
            ell_i = ell_pad[i * Br : (i + 1) * Br]
            m_i = m_pad[i * Br : (i + 1) * Br]
            br = Q_i.shape[0]

            S_ij = scale * (Q_i @ K_j.T)
            causal = _causal_block_mask(i, j, Br, Bc, br, bc)
            S_masked = jnp.where(causal, S_ij, jnp.full_like(S_ij, -1e9))

            P_ij = jnp.exp(S_masked - m_i[:, None]) / ell_i[:, None]
            key_i, subkey = jax.random.split(key_i)
            Z_ij = jax.lax.cond(
                p_drop > 0,
                lambda: jax.random.bernoulli(subkey, 1 - p_drop, S_ij.shape).astype(P_ij.dtype),
                lambda: jnp.ones_like(P_ij),
            )
            P_drop = P_ij * Z_ij

            dV_j_i = dV_j_i + P_drop.T @ dO_i
            dP_drop = dO_i @ V_j.T
            dP_ij = dP_drop * Z_ij
            D_i = jnp.sum(dO_i * O_i, axis=1)
            dS_ij = P_ij * (dP_ij - D_i[:, None])
            dQ_i_new = dQ_i + scale * (dS_ij @ K_j)
            dK_j_i = dK_j_i + scale * (dS_ij.T @ Q_i)

            dQ_c_i = dQ_c_i.at[i * Br : i * Br + br].set(dQ_i_new)
            return (dQ_c_i, dK_j_i, dV_j_i, key_i)

        dQ_c, dK_j, dV_j, key_c = jax.lax.fori_loop(0, Tr, body_i, (dQ_c, dK_j, dV_j, key_c))
        dK_c = dK_c.at[j * Bc : (j + 1) * Bc].set(dK_j)
        dV_c = dV_c.at[j * Bc : (j + 1) * Bc].set(dV_j)
        return (dQ_c, dK_c, dV_c, key_c)

    dQ, dK, dV, _ = jax.lax.fori_loop(0, Tc, body_j, (dQ, dK, dV, key))
    return dQ[:S], dK[:S], dV[:S]


# ---------- FlashAttention-2 Algorithm 1 (forward) and Algorithm 2 (backward) ----------
# ---------- FlashAttention-3 (Alg 1–4) uses the same block recurrence; Alg 1/2/4 = producer-consumer
#     and 3-stage pipelining (CTA/warpgroups, WGMMA, SMEM); Alg 3 = backward with D=rowsum(dO◦O).
#     In JAX we implement the same math; flash3 reuses _flash2_forward_single / _flash2_backward_single.
# Loop order: outer over query blocks i, inner over kv blocks j. L = logsumexp (m + log(ℓ)).

def _flash2_forward_single(
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    Br: int,
    Bc: int,
    scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Algorithm 1 (FA2): one head. Returns O (S,D), L (S) logsumexp."""
    S, D = Q.shape
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    S_pad = max(Tr * Br, Tc * Bc)
    Q_pad = jnp.zeros((S_pad, D), dtype=Q.dtype).at[:S].set(Q)
    K_pad = jnp.zeros((S_pad, D), dtype=K.dtype).at[:S].set(K)
    V_pad = jnp.zeros((S_pad, D), dtype=V.dtype).at[:S].set(V)

    O_out = jnp.zeros((S_pad, D), dtype=Q.dtype)
    L_out = jnp.full(S_pad, -1e9, dtype=Q.dtype)

    def body_i(i, carry):
        O_out_c, L_out_c = carry
        Q_i = Q_pad[i * Br : (i + 1) * Br]
        br = Q_i.shape[0]
        O_i = jnp.zeros((br, D), dtype=Q.dtype)
        ell_i = jnp.zeros(br, dtype=Q.dtype)
        m_i = jnp.full(br, -1e9, dtype=Q.dtype)

        def body_j(j, carry_inner):
            O_i_c, ell_i_c, m_i_c = carry_inner
            K_j = K_pad[j * Bc : (j + 1) * Bc]
            V_j = V_pad[j * Bc : (j + 1) * Bc]
            bc = K_j.shape[0]

            S_ij = scale * (Q_i @ K_j.T)
            causal = _causal_block_mask(i, j, Br, Bc, br, bc)
            S_masked = jnp.where(causal, S_ij, jnp.full_like(S_ij, -1e9))

            m_new = jnp.maximum(m_i_c, jnp.max(S_masked, axis=1))
            P_tilde = jnp.exp(S_masked - m_new[:, None])
            ell_new = jnp.exp(m_i_c - m_new) * ell_i_c + jnp.sum(P_tilde, axis=1)
            O_i_new = jnp.exp(m_i_c - m_new)[:, None] * O_i_c + P_tilde @ V_j

            return (O_i_new, ell_new, m_new)

        O_i, ell_i, m_i = jax.lax.fori_loop(0, Tc, body_j, (O_i, ell_i, m_i))
        O_i_final = O_i / ell_i[:, None]
        L_i = m_i + jnp.log(ell_i)

        O_out_c = O_out_c.at[i * Br : i * Br + br].set(O_i_final)
        L_out_c = L_out_c.at[i * Br : i * Br + br].set(L_i)
        return (O_out_c, L_out_c)

    O_out, L_out = jax.lax.fori_loop(0, Tr, body_i, (O_out, L_out))
    return O_out[:S], L_out[:S]


def _flash2_backward_single(
    dO: jax.Array,
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    O: jax.Array,
    L: jax.Array,
    Br: int,
    Bc: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Algorithm 2 (FA2 backward): one head. Returns dQ, dK, dV (S, D)."""
    S, D = Q.shape
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    S_pad = max(Tr * Br, Tc * Bc)
    Q_pad = jnp.zeros((S_pad, D)).at[:S].set(Q)
    K_pad = jnp.zeros((S_pad, D)).at[:S].set(K)
    V_pad = jnp.zeros((S_pad, D)).at[:S].set(V)
    O_pad = jnp.zeros((S_pad, D)).at[:S].set(O)
    dO_pad = jnp.zeros((S_pad, D)).at[:S].set(dO)
    L_pad = jnp.full(S_pad, -1e9).at[:S].set(L)

    D_vec = jnp.sum(dO * O, axis=1)
    D_pad = jnp.zeros(S_pad).at[:S].set(D_vec)

    dQ = jnp.zeros((S_pad, D))
    dK = jnp.zeros((S_pad, D))
    dV = jnp.zeros((S_pad, D))

    def body_j(j, carry):
        dQ_c, dK_c, dV_c = carry
        K_j = K_pad[j * Bc : (j + 1) * Bc]
        V_j = V_pad[j * Bc : (j + 1) * Bc]
        bc = K_j.shape[0]
        dK_j = jnp.zeros_like(K_j)
        dV_j = jnp.zeros_like(V_j)

        def body_i(i, carry_inner):
            dQ_c_i, dK_j_i, dV_j_i = carry_inner
            Q_i = Q_pad[i * Br : (i + 1) * Br]
            O_i = O_pad[i * Br : (i + 1) * Br]
            dO_i = dO_pad[i * Br : (i + 1) * Br]
            dQ_i = dQ_c_i[i * Br : (i + 1) * Br]
            L_i = L_pad[i * Br : (i + 1) * Br]
            br = Q_i.shape[0]

            S_ij = scale * (Q_i @ K_j.T)
            causal = _causal_block_mask(i, j, Br, Bc, br, bc)
            S_masked = jnp.where(causal, S_ij, jnp.full_like(S_ij, -1e9))

            P_ij = jnp.exp(S_masked - L_i[:, None])
            dV_j_i = dV_j_i + P_ij.T @ dO_i
            dP_ij = dO_i @ V_j.T
            D_i = D_pad[i * Br : (i + 1) * Br]
            dS_ij = P_ij * (dP_ij - D_i[:, None])
            dQ_i_new = dQ_i + scale * (dS_ij @ K_j)
            dK_j_i = dK_j_i + scale * (dS_ij.T @ Q_i)

            dQ_c_i = dQ_c_i.at[i * Br : i * Br + br].set(dQ_i_new)
            return (dQ_c_i, dK_j_i, dV_j_i)

        dQ_c, dK_j, dV_j = jax.lax.fori_loop(0, Tr, body_i, (dQ_c, dK_j, dV_j))
        dK_c = dK_c.at[j * Bc : (j + 1) * Bc].set(dK_j)
        dV_c = dV_c.at[j * Bc : (j + 1) * Bc].set(dV_j)
        return (dQ_c, dK_c, dV_c)

    dQ, dK, dV = jax.lax.fori_loop(0, Tc, body_j, (dQ, dK, dV))
    return dQ[:S], dK[:S], dV[:S]


def _flash2_single_impl(Br: int, Bc: int):
    """Single-head FlashAttention-2 with custom_vjp (Alg 1 fwd, Alg 2 bwd)."""

    def fwd(Q, K, V):
        S, D = Q.shape
        tau = D**-0.5
        O, L = _flash2_forward_single(Q, K, V, Br, Bc, tau)
        return O, (L, Q, K, V, O, Br, Bc, tau)

    def bwd(residual, dO):
        L, Q, K, V, O, Br, Bc, tau = residual
        dQ, dK, dV = _flash2_backward_single(dO, Q, K, V, O, L, Br, Bc, tau)
        return (dQ, dK, dV)

    @jax.custom_vjp
    def fn(Q, K, V):
        out, _ = fwd(Q, K, V)
        return out

    fn.defvjp(fwd, bwd)
    return fn


def _flash_single_impl(Br: int, Bc: int, p_drop: float = 0.0):
    """Single-head Flash with custom_vjp; returns callable that takes (Q,K,V,key) -> O."""

    def fwd(Q, K, V, key):
        S, D = Q.shape
        tau = D**-0.5
        O, ell, m, _ = _flash_forward_single(Q, K, V, Br, Bc, tau, p_drop, key)
        return O, (ell, m, key, Q, K, V, O, Br, Bc, tau)

    def bwd(residual, dO):
        ell, m, key, Q, K, V, O, Br, Bc, tau = residual
        dQ, dK, dV = _flash_backward_single(dO, Q, K, V, O, ell, m, Br, Bc, tau, p_drop, key)
        return (dQ, dK, dV, None)

    @jax.custom_vjp
    def fn(Q, K, V, key):
        out, _ = fwd(Q, K, V, key)
        return out

    fn.defvjp(fwd, bwd)
    return fn


def _flash_forward_single_sparse(
    Q: jax.Array,
    K: jax.Array,
    V: jax.Array,
    M: jax.Array,
    Br: int,
    Bc: int,
    scale: float,
    p_drop: float,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Algorithm 5: block-sparse forward. M (Tr, Tc) block mask; M_ij=0 => skip block (i,j)."""
    S, D = Q.shape
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    S_pad = max(Tr * Br, Tc * Bc)
    Q_pad = jnp.zeros((S_pad, D), dtype=Q.dtype).at[:S].set(Q)
    K_pad = jnp.zeros((S_pad, D), dtype=K.dtype).at[:S].set(K)
    V_pad = jnp.zeros((S_pad, D), dtype=V.dtype).at[:S].set(V)

    O = jnp.zeros((S_pad, D), dtype=Q.dtype)
    ell = jnp.zeros(S_pad, dtype=Q.dtype)
    m = jnp.full(S_pad, -1e9, dtype=Q.dtype)

    def body_j(j, carry):
        O_c, ell_c, m_c, key_c = carry
        K_j = K_pad[j * Bc : (j + 1) * Bc]
        V_j = V_pad[j * Bc : (j + 1) * Bc]
        bc = K_j.shape[0]

        def body_i(i, carry_inner):
            O_c, ell_c, m_c, key_c = carry_inner

            def do_block(carry):
                O_cb, ell_cb, m_cb, key_cb = carry
                Q_i = Q_pad[i * Br : (i + 1) * Br]
                O_blk = O_cb[i * Br : (i + 1) * Br]
                ell_blk = ell_cb[i * Br : (i + 1) * Br]
                m_blk = m_cb[i * Br : (i + 1) * Br]
                br = Q_i.shape[0]
                S_ij = scale * (Q_i @ K_j.T)
                causal = _causal_block_mask(i, j, Br, Bc, br, bc)
                S_masked = jnp.where(causal, S_ij, jnp.full_like(S_ij, -1e9))
                m_ij = jnp.max(S_masked, axis=1)
                P_ij = jnp.exp(S_masked - m_ij[:, None])
                ell_ij = jnp.sum(P_ij, axis=1)
                m_new = jnp.maximum(m_blk, m_ij)
                ell_new = jnp.exp(m_blk - m_new) * ell_blk + jnp.exp(m_ij - m_new) * ell_ij
                key_cb, subkey = jax.random.split(key_cb)
                P_drop = jax.lax.cond(
                    p_drop > 0,
                    lambda: jax.random.bernoulli(subkey, 1 - p_drop, P_ij.shape).astype(P_ij.dtype) * P_ij / (1 - p_drop),
                    lambda: P_ij,
                )
                O_blk_new = (jnp.exp(m_blk - m_new)[:, None] * O_blk + jnp.exp(m_ij - m_new)[:, None] * (P_drop @ V_j)) / ell_new[:, None]
                O_cb = O_cb.at[i * Br : i * Br + br].set(O_blk_new)
                ell_cb = ell_cb.at[i * Br : i * Br + br].set(ell_new)
                m_cb = m_cb.at[i * Br : i * Br + br].set(m_new)
                return (O_cb, ell_cb, m_cb, key_cb)

            return jax.lax.cond(M[i, j] != 0, do_block, lambda c: c, carry_inner)

        O_c, ell_c, m_c, key_c = jax.lax.fori_loop(0, Tr, body_i, (O_c, ell_c, m_c, key_c))
        return (O_c, ell_c, m_c, key_c)

    O, ell, m, key = jax.lax.fori_loop(0, Tc, body_j, (O, ell, m, key))
    return O[:S], ell[:S], m[:S], key


# Block sizes; p_drop=0 for training stability.
_BR1, _BC1 = 64, 128
_BR2, _BC2 = 128, 256
_BR3, _BC3 = 128, 256  # FA3: same recurrence as FA2 (Alg 1–4 describe GPU pipeline)

_flash_fn_1 = _flash_single_impl(_BR1, _BC1, 0.0)


def _flash_batched(q: jax.Array, k: jax.Array, v: jax.Array, Br: int, Bc: int) -> jax.Array:
    """(B,H,S,D) -> (B,H,S,D) using FlashAttention-1, vmapped over batch and head."""
    B, H, S, D = q.shape
    Q = q.reshape(B * H, S, D)
    K = k.reshape(B * H, S, D)
    V = v.reshape(B * H, S, D)
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, B * H)
    flash = _flash_single_impl(Br, Bc, 0.0)
    O = jax.vmap(flash)(Q, K, V, keys)
    return O.reshape(B, H, S, D)


def _flash2_batched(q: jax.Array, k: jax.Array, v: jax.Array, Br: int, Bc: int) -> jax.Array:
    """(B,H,S,D) -> (B,H,S,D) using FlashAttention-2 Alg 1+2, vmapped over batch and head."""
    B, H, S, D = q.shape
    Q = q.reshape(B * H, S, D)
    K = k.reshape(B * H, S, D)
    V = v.reshape(B * H, S, D)
    flash2_fn = _flash2_single_impl(Br, Bc)
    O = jax.vmap(flash2_fn)(Q, K, V)
    return O.reshape(B, H, S, D)


def flash1(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None) -> jax.Array:
    """FlashAttention-1 forward (Alg 2) + backward (Alg 4). Block sizes Br=64, Bc=128."""
    return _flash_batched(q, k, v, _BR1, _BC1)


def flash2(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None) -> jax.Array:
    """FlashAttention-2 forward (Alg 1) + backward (Alg 2). Block sizes Br=128, Bc=256."""
    return _flash2_batched(q, k, v, _BR2, _BC2)


def flash3(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None) -> jax.Array:
    """FlashAttention-3 (Alg 1–4): same block recurrence as FA2; Alg 1/2/4 forward, Alg 3 backward (D=rowsum(dO◦O))."""
    return _flash2_batched(q, k, v, _BR3, _BC3)


def _causal_block_sparsity(Tr: int, Tc: int, Br: int, Bc: int) -> jax.Array:
    """Block mask for causal: M[i,j]=1 iff block (i,j) has any valid (q,k) pair."""
    i = jnp.arange(Tr)[:, None]
    j = jnp.arange(Tc)[None, :]
    return (j * Bc < (i + 1) * Br).astype(jnp.float32)


def flash_sparse(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Block-sparse FlashAttention forward (Alg 5). Causal block mask M_ij; backward via autodiff."""
    B, H, S, D = q.shape
    Br, Bc = _BR1, _BC1
    Tr = (S + Br - 1) // Br
    Tc = (S + Bc - 1) // Bc
    M = _causal_block_sparsity(Tr, Tc, Br, Bc)
    Q = q.reshape(B * H, S, D)
    K = k.reshape(B * H, S, D)
    V = v.reshape(B * H, S, D)
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, B * H)
    scale = D**-0.5
    O, _, _, _ = jax.vmap(
        lambda qq, kk, vv, kkkey: _flash_forward_single_sparse(qq, kk, vv, M, Br, Bc, scale, 0.0, kkkey),
        in_axes=(0, 0, 0, 0),
    )(Q, K, V, keys)
    return O.reshape(B, H, S, D)
