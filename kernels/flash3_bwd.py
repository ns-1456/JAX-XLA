"""
FlashAttention-3 backward (FlashAttentions_PseudoCode.txt).

Implements the same block recurrence as FA2, corresponding to:
- Algorithm 3: FlashAttention-3 backward pass with warp specialization.
  Step 1: D = rowsum(dO ◦ O) (preprocessing).
  Steps 16–28: per key block j, init dK_j, dV_j; for each i load Q_i, O_i, dO_i, L_i, D_i;
  S_ij = Q_i K_j^T; P_ij = exp(S_ij - L_i); dV_j += P_ij^T dO_i; dP_ij = dO_i V_j^T;
  dS_ij = P_ij ◦ (dP_ij - D_i); dQ_i += dS_ij K_j; dK_j += dS_ij^T Q_i.

Producer warpgroup (loads K_j,V_j then Q_i,dO_i), consumer warpgroups, and dQ-writer warp
with atomic add are GPU-specific and not modeled here; this kernel encodes the FA3 backward
math in Triton (grid over query blocks i, atomic add for dK/dV).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _flash3_bwd_kernel(
    Q, K, V, O, dO, L, D,
    dQ, dK, dV,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_db, stride_dh, stride_dm,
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
    d_ptrs = D + bh * stride_dh + offs_m * stride_dm
    dq_ptrs = dQ + bh * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    o = tl.load(o_ptrs, mask=q_mask, other=0.0)
    do = tl.load(do_ptrs, mask=q_mask, other=0.0)
    L_i = tl.load(l_ptrs, mask=offs_m < seq_len, other=0.0)
    D_i = tl.load(d_ptrs, mask=offs_m < seq_len, other=0.0)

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


def flash3_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    L: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashAttention-3 backward (Alg 3). D = rowsum(dO ◦ O). Returns (dQ, dK, dV)."""
    batch, num_heads, seq_len, head_dim = q.shape
    scale = scale or (head_dim ** -0.5)
    D = (dout * o).sum(dim=-1)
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
    _flash3_bwd_kernel[grid](
        q, k, v, o, dout, L, D,
        dq, dk, dv,
        stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
        stride_kb=k.stride(0), stride_kh=k.stride(1), stride_kn=k.stride(2), stride_kd=k.stride(3),
        stride_vb=v.stride(0), stride_vh=v.stride(1), stride_vn=v.stride(2), stride_vd=v.stride(3),
        stride_ob=o.stride(0), stride_oh=o.stride(1), stride_om=o.stride(2), stride_od=o.stride(3),
        stride_dob=dout.stride(0), stride_doh=dout.stride(1), stride_dom=dout.stride(2), stride_dod=dout.stride(3),
        stride_lb=L.stride(0), stride_lh=L.stride(1), stride_lm=L.stride(2),
        stride_db=D.stride(0), stride_dh=D.stride(1), stride_dm=D.stride(2),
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
