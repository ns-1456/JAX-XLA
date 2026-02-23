"""
FlashAttention-3 forward (FlashAttentions_PseudoCode.txt).

Implements the same block recurrence as FA2, corresponding to:
- Algorithm 1: FlashAttention-3 forward pass without intra-consumer overlapping (CTA view).
  Steps 13–25: per query block i, init O_i, ℓ_i, m_i; for each j load K_j,V_j; compute S_ij = Q_i K_j^T;
  m_i, P_ij, ℓ_i; O_i = diag(exp(m_old - m_i))^{-1} O_i + P_ij V_j; final O_i = O_i/ℓ_i, L_i = m_i + log(ℓ_i).
- Algorithm 2: Consumer warpgroup forward (same recurrence, WGMMA).
- Algorithm 4: 3-stage pipelining consumer (same recurrence, overlapped GEMMs).

Producer-consumer warpgroups, WGMMA, and s-stage pipelining are GPU micro-architecture details
not modeled here; this kernel encodes the FA3 block recurrence in Triton.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _flash3_fwd_kernel(
    Q, K, V, O, L,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    seq_len,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    # Per query block i (Alg 1 line 12–25): load Q_i, init O_i, ℓ_i, m_i; loop j.
    pid = tl.program_id(0)
    num_block_m = (seq_len + BLOCK_M - 1) // BLOCK_M
    num_block_n = (seq_len + BLOCK_N - 1) // BLOCK_N
    block_m = pid % num_block_m
    bh = pid // num_block_m
    start_m = block_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + bh * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_o = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for block_n in range(num_block_n):
        start_n = block_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K + bh * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd
        v_ptrs = V + bh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k_mask = offs_n[None, :] < seq_len
        v_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)
        v = tl.load(v_ptrs, mask=v_mask, other=0.0)

        s_ij = tl.dot(q, tl.trans(k)) * scale
        if IS_CAUSAL:
            causal_mask = offs_m[:, None] >= offs_n[None, :]
            s_ij = tl.where(causal_mask, s_ij, float("-inf"))
        s_ij = tl.where(offs_m[:, None] < seq_len, s_ij, float("-inf"))
        s_ij = tl.where(offs_n[None, :] < seq_len, s_ij, float("-inf"))

        m_ij = tl.max(s_ij, axis=1)
        p_ij = tl.exp(s_ij - m_ij[:, None])
        l_ij = tl.sum(p_ij, axis=1)

        m_new = tl.maximum(m_i, m_ij)
        alpha_old = tl.exp(m_i - m_new)
        alpha_ij = tl.exp(m_ij - m_new)
        l_new = alpha_old * l_i + alpha_ij * l_ij

        acc_o = acc_o * alpha_old[:, None]
        pv = tl.dot(p_ij.to(v.dtype), v)
        acc_o = acc_o + alpha_ij[:, None] * pv
        acc_o = acc_o / l_new[:, None]

        m_i = m_new
        l_i = l_new

    o_ptrs = O + bh * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc_o, mask=q_mask)
    l_i_final = m_i + tl.log(l_i)
    l_ptrs = L + bh * stride_lh + offs_m * stride_lm
    tl.store(l_ptrs, l_i_final, mask=offs_m < seq_len)


def flash3_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention-3 forward. Same block recurrence as FA2 (Alg 1/2/4). Returns (O, L)."""
    batch, num_heads, seq_len, head_dim = q.shape
    assert q.is_cuda and k.is_cuda and v.is_cuda
    scale = scale or (head_dim ** -0.5)
    o = torch.empty_like(q)
    L = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_D = triton.next_power_of_2(head_dim)
    if BLOCK_D > 128:
        BLOCK_D = 128
    num_block_m = (seq_len + BLOCK_M - 1) // BLOCK_M
    grid = (batch * num_heads * num_block_m,)
    _flash3_fwd_kernel[grid](
        q, k, v, o, L,
        stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
        stride_kb=k.stride(0), stride_kh=k.stride(1), stride_kn=k.stride(2), stride_kd=k.stride(3),
        stride_vb=v.stride(0), stride_vh=v.stride(1), stride_vn=v.stride(2), stride_vd=v.stride(3),
        stride_ob=o.stride(0), stride_oh=o.stride(1), stride_om=o.stride(2), stride_od=o.stride(3),
        stride_lb=L.stride(0), stride_lh=L.stride(1), stride_lm=L.stride(2),
        seq_len=seq_len,
        scale=scale,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        IS_CAUSAL=causal,
    )
    return o, L
