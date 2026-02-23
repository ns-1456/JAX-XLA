"""
FlashAttention-1 in Triton: Forward + Backward
==============================================
Self-contained Triton kernels implementing FlashAttention-1 (Algorithm 2 & 4).
- Forward: block-wise online softmax, causal masking, O and L for backward.
- Backward: uses O and L; atomic add for dK/dV; fused dQ/dK/dV in one pass.

Requires: torch, triton. Q,K,V: (batch, num_heads, seq_len, head_dim).

Source (pseudocode and algorithms):
  Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré.
  "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness."
  NeurIPS 2022. https://arxiv.org/abs/2205.14135
"""

# =============================================================================
# Paper pseudocode (Dao et al., NeurIPS 2022, arXiv:2205.14135)
# =============================================================================
#
# Algorithm 2 — FlashAttention Forward Pass
# ------------------------------------------
# Require: Q, K, V in HBM; on-chip SRAM size M; scale τ; mask; dropout p_drop.
# Block sizes: Bc = M/(4d), Br = min(M/(4d), d).
# Initialize O=0, ℓ=0, m=-∞ in HBM.
# Partition Q into Tr blocks Q_i (Br×d), K,V into Tc blocks K_j,V_j (Bc×d).
#
#   for j = 1 to Tc do
#     Load K_j, V_j from HBM to SRAM.
#     for i = 1 to Tr do
#       Load Q_i, O_i, ℓ_i, m_i from HBM to SRAM.
#       On chip: S_ij = τ * Q_i @ K_j^T
#       On chip: S_masked = mask(S_ij)
#       On chip: m̃_ij = rowmax(S_masked), P̃_ij = exp(S_masked - m̃_ij), ℓ̃_ij = rowsum(P̃_ij)
#       On chip: m_new = max(m_i, m̃_ij), ℓ_new = exp(m_i - m_new)*ℓ_i + exp(m̃_ij - m_new)*ℓ̃_ij
#       On chip: P_dropped = dropout(P̃_ij, p_drop)
#       Write O_i ← (ℓ_new)^{-1} * (exp(m_i - m_new)*ℓ_i*O_i + exp(m̃_ij - m_new)*P_dropped*V_j)
#       Write ℓ_i ← ℓ_new, m_i ← m_new to HBM.
#     end for
#   end for
#   Return O, ℓ, m, R.
#
# Algorithm 4 — FlashAttention Backward Pass
# -------------------------------------------
# Require: Q, K, V, O, dO, ℓ, m in HBM; scale τ; mask; dropout p_drop; R from forward.
# Block sizes Bc, Br as above. Partition into blocks as in forward.
#
#   for j = 1 to Tc do
#     Load K_j, V_j to SRAM. Initialize dK̃_j = 0, dṼ_j = 0 on SRAM.
#     for i = 1 to Tr do
#       Load Q_i, O_i, dO_i, dQ_i, ℓ_i, m_i from HBM.
#       On chip: S_ij = τ * Q_i @ K_j^T, S_masked = mask(S_ij)
#       On chip: P_ij = (1/ℓ_i) * exp(S_masked - m_i)
#       On chip: P_dropped = P_ij ◦ Z_ij (dropout mask)
#       On chip: dṼ_j += P_dropped^T @ dO_i
#       On chip: dP_dropped = dO_i @ V_j^T, dP_ij = dP_dropped ◦ Z_ij
#       On chip: D_i = rowsum(dO_i ◦ O_i)
#       On chip: dS_ij = P_ij ◦ (dP_ij - D_i)
#       Write dQ_i += τ * dS_ij @ K_j to HBM.
#       On chip: dK̃_j += τ * dS_ij^T @ Q_i
#     end for
#     Write dK_j ← dK̃_j, dV_j ← dṼ_j to HBM.
#   end for
#   Return dQ, dK, dV.
#
# =============================================================================

import torch
import triton
import triton.language as tl


# -----------------------------------------------------------------------------
# Forward kernel: online softmax over K/V blocks, output O and log-sum-exp L
# -----------------------------------------------------------------------------

@triton.jit
def _flash1_fwd_kernel(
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
    pid = tl.program_id(0)
    batch_heads = tl.num_programs(0)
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


def flash1_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention-1 forward. Returns (O, L) with L for backward."""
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
    _flash1_fwd_kernel[grid](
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


# -----------------------------------------------------------------------------
# Backward kernel: D = rowsum(dO ◦ O); atomic add for dK, dV; fused dQ accumulation
# -----------------------------------------------------------------------------

@triton.jit
def _flash1_bwd_kernel(
    Q, K, V, O, dO, L,
    dQ, dK, dV,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    seq_len,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    num_block_m = (seq_len + BLOCK_M - 1) // BLOCK_M
    num_block_n = (seq_len + BLOCK_N - 1) // BLOCK_N
    block_m = pid % num_block_m
    bh = pid // num_block_m
    start_m = block_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + bh * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    o_ptrs = O + bh * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    do_ptrs = dO + bh * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod
    l_ptrs = L + bh * stride_lh + offs_m * stride_lm
    dq_ptrs = dQ + bh * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    o = tl.load(o_ptrs, mask=q_mask, other=0.0)
    do = tl.load(do_ptrs, mask=q_mask, other=0.0)
    L_i = tl.load(l_ptrs, mask=offs_m < seq_len, other=0.0)

    dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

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

        p_ij = tl.exp(s_ij - L_i[:, None])
        dv_contrib = tl.dot(tl.trans(p_ij.to(v.dtype)), do)
        dp_ij = tl.dot(do, tl.trans(v))
        D_i = tl.sum(do * o, axis=1)
        ds_ij = p_ij * (dp_ij - D_i[:, None])
        dq_acc += tl.dot(ds_ij.to(q.dtype), k) * scale
        dk_contrib = tl.dot(tl.trans(ds_ij.to(k.dtype)), q) * scale

        dk_ptrs = dK + bh * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd
        dv_ptrs = dV + bh * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd
        dk_mask = offs_n[:, None] < seq_len
        dv_mask = offs_n[:, None] < seq_len
        tl.atomic_add(dk_ptrs, dk_contrib.to(K.dtype.element_ty), mask=dk_mask)
        tl.atomic_add(dv_ptrs, dv_contrib.to(V.dtype.element_ty), mask=dv_mask)

    tl.store(dq_ptrs, dq_acc.to(q.dtype), mask=q_mask)


def flash1_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    L: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashAttention-1 backward. Returns (dQ, dK, dV). L is from flash1_forward."""
    batch, num_heads, seq_len, head_dim = q.shape
    scale = scale or (head_dim ** -0.5)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_D = triton.next_power_of_2(head_dim)
    if BLOCK_D > 128:
        BLOCK_D = 128
    num_block_m = (seq_len + BLOCK_M - 1) // BLOCK_M
    grid = (batch * num_heads * num_block_m,)
    _flash1_bwd_kernel[grid](
        q, k, v, o, dout, L,
        dq, dk, dv,
        stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
        stride_kb=k.stride(0), stride_kh=k.stride(1), stride_kn=k.stride(2), stride_kd=k.stride(3),
        stride_vb=v.stride(0), stride_vh=v.stride(1), stride_vn=v.stride(2), stride_vd=v.stride(3),
        stride_ob=o.stride(0), stride_oh=o.stride(1), stride_om=o.stride(2), stride_od=o.stride(3),
        stride_dob=dout.stride(0), stride_doh=dout.stride(1), stride_dom=dout.stride(2), stride_dod=dout.stride(3),
        stride_lb=L.stride(0), stride_lh=L.stride(1), stride_lm=L.stride(2),
        stride_dqb=dq.stride(0), stride_dqh=dq.stride(1), stride_dqm=dq.stride(2), stride_dqd=dq.stride(3),
        stride_dkb=dk.stride(0), stride_dkh=dk.stride(1), stride_dkn=dk.stride(2), stride_dkd=dk.stride(3),
        stride_dvb=dv.stride(0), stride_dvh=dv.stride(1), stride_dvn=dv.stride(2), stride_dvd=dv.stride(3),
        seq_len=seq_len,
        scale=scale,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        IS_CAUSAL=causal,
    )
    return dq, dk, dv
