"""
Compare Triton Flash kernels to a PyTorch dense causal attention reference.
Reports max absolute error and relative error; optional gradcheck for backward.
"""

from __future__ import annotations

import sys

import torch

# Dense causal attention reference (PyTorch)
def dense_causal_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Dense causal attention: S = scale * Q@K^T, causal mask, softmax, O = P@V. (B,H,N,d)."""
    _, _, seq_len, head_dim = q.shape
    scale = scale or (head_dim ** -0.5)
    # (B, H, N, d) @ (B, H, d, N) -> (B, H, N, N)
    s = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
    s = s.masked_fill(~causal, float("-inf"))
    p = torch.softmax(s.float(), dim=-1).to(s.dtype)
    o = torch.matmul(p, v)
    return o


def _check_flash1(device: torch.device, dtype: torch.dtype, batch: int, seq_len: int, num_heads: int, head_dim: int) -> bool:
    from kernels.flash1_fwd import flash1_forward
    from kernels.flash1_bwd import flash1_backward

    scale = head_dim ** -0.5
    q = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1

    # Forward
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    o_flash, L = flash1_forward(q, k, v, causal=True, scale=scale)

    diff = (o_flash.float() - o_ref.float()).abs()
    max_abs = diff.max().item()
    rel = diff / (o_ref.float().abs() + 1e-5)
    max_rel = rel.max().item()
    print(f"  Flash1 fwd: max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
    ok_fwd = max_abs < 1e-2 and max_rel < 1e-1
    if not ok_fwd:
        print(f"  FAIL Flash1 forward (tolerance 1e-2 abs, 1e-1 rel)")
        return False

    # Backward via gradcheck-style: compare dQ,dK,dV to autograd on dense
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    dout = torch.randn_like(o_ref, device=device, dtype=dtype) * 0.1
    o_ref.backward(dout)
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()
    q.grad = None
    k.grad = None
    v.grad = None

    q2 = q.detach().requires_grad_(False)
    k2 = k.detach().requires_grad_(False)
    v2 = v.detach().requires_grad_(False)
    o_flash, L = flash1_forward(q2, k2, v2, causal=True, scale=scale)
    dq_flash, dk_flash, dv_flash = flash1_backward(dout, q2, k2, v2, o_flash, L, causal=True, scale=scale)

    for name, a, b in [("dQ", dq_ref, dq_flash), ("dK", dk_ref, dk_flash), ("dV", dv_ref, dv_flash)]:
        diff = (a.float() - b.float()).abs()
        max_abs = diff.max().item()
        denom = a.float().abs() + 1e-5
        max_rel = (diff / denom).max().item()
        print(f"  Flash1 bwd {name}: max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
        if max_abs >= 1e-1 or max_rel >= 1.0:
            print(f"  FAIL Flash1 backward {name} (tolerance 1e-1 abs, 1.0 rel)")
            return False
    print("  Flash1 OK")
    return True


def _check_flash2(device: torch.device, dtype: torch.dtype, batch: int, seq_len: int, num_heads: int, head_dim: int) -> bool:
    from kernels.flash2_fwd import flash2_forward
    from kernels.flash2_bwd import flash2_backward

    scale = head_dim ** -0.5
    q = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1

    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    o_flash, L = flash2_forward(q, k, v, causal=True, scale=scale)
    diff = (o_flash.float() - o_ref.float()).abs()
    max_abs = diff.max().item()
    max_rel = (diff / (o_ref.float().abs() + 1e-5)).max().item()
    print(f"  Flash2 fwd: max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
    if max_abs >= 1e-2 or max_rel >= 1e-1:
        print("  FAIL Flash2 forward")
        return False

    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    dout = torch.randn_like(o_ref, device=device, dtype=dtype) * 0.1
    o_ref.backward(dout)
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()
    q.grad = None
    k.grad = None
    v.grad = None

    q2 = q.detach().requires_grad_(False)
    k2 = k.detach().requires_grad_(False)
    v2 = v.detach().requires_grad_(False)
    o_flash, L = flash2_forward(q2, k2, v2, causal=True, scale=scale)
    dq_flash, dk_flash, dv_flash = flash2_backward(dout, q2, k2, v2, o_flash, L, causal=True, scale=scale)
    for name, a, b in [("dQ", dq_ref, dq_flash), ("dK", dk_ref, dk_flash), ("dV", dv_ref, dv_flash)]:
        max_abs = (a.float() - b.float()).abs().max().item()
        max_rel = ((a.float() - b.float()).abs() / (a.float().abs() + 1e-5)).max().item()
        print(f"  Flash2 bwd {name}: max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
        if max_abs >= 1e-1 or max_rel >= 1.0:
            print(f"  FAIL Flash2 backward {name}")
            return False
    print("  Flash2 OK")
    return True


def _check_flash3(device: torch.device, dtype: torch.dtype, batch: int, seq_len: int, num_heads: int, head_dim: int) -> bool:
    from kernels import flash3_forward, flash3_backward
    if flash3_forward is None:
        print("  Flash3 (unavailable) skip")
        return True
    scale = head_dim ** -0.5
    q = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    o_flash, L = flash3_forward(q, k, v, causal=True, scale=scale)
    max_abs = (o_flash.float() - o_ref.float()).abs().max().item()
    print(f"  Flash3 fwd: max_abs={max_abs:.2e}")
    if max_abs >= 1e-2:
        print("  FAIL Flash3 forward")
        return False

    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    dout = torch.randn_like(o_ref, device=device, dtype=dtype) * 0.1
    o_ref.backward(dout)
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()
    q.grad = None
    k.grad = None
    v.grad = None

    q2 = q.detach().requires_grad_(False)
    k2 = k.detach().requires_grad_(False)
    v2 = v.detach().requires_grad_(False)
    o_flash, L = flash3_forward(q2, k2, v2, causal=True, scale=scale)
    dq_flash, dk_flash, dv_flash = flash3_backward(dout, q2, k2, v2, o_flash, L, causal=True, scale=scale)
    for name, a, b in [("dQ", dq_ref, dq_flash), ("dK", dk_ref, dk_flash), ("dV", dv_ref, dv_flash)]:
        max_abs = (a.float() - b.float()).abs().max().item()
        max_rel = ((a.float() - b.float()).abs() / (a.float().abs() + 1e-5)).max().item()
        print(f"  Flash3 bwd {name}: max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
        if max_abs >= 1e-1 or max_rel >= 1.0:
            print(f"  FAIL Flash3 backward {name}")
            return False
    print("  Flash3 OK")
    return True


def _check_flash_sparse(device: torch.device, dtype: torch.dtype, batch: int, seq_len: int, num_heads: int, head_dim: int) -> bool:
    from kernels.flash_sparse_fwd import flash_sparse_forward
    scale = head_dim ** -0.5
    q = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    o_ref = dense_causal_attention_forward(q, k, v, scale=scale)
    o_flash, _ = flash_sparse_forward(q, k, v, causal=True, scale=scale)
    max_abs = (o_flash.float() - o_ref.float()).abs().max().item()
    print(f"  Flash_sparse fwd: max_abs={max_abs:.2e}")
    if max_abs >= 1e-2:
        print("  FAIL Flash_sparse forward")
        return False
    print("  Flash_sparse OK")
    return True


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available, skip Triton correctness")
        sys.exit(0)
    device = torch.device("cuda")
    dtype = torch.float16
    configs = [
        (1, 128, 4, 64),
        (2, 256, 4, 64),
        (1, 512, 8, 64),
    ]
    all_ok = True
    for batch, seq_len, num_heads, head_dim in configs:
        print(f"Config batch={batch} seq_len={seq_len} num_heads={num_heads} head_dim={head_dim}")
        if not _check_flash1(device, dtype, batch, seq_len, num_heads, head_dim):
            all_ok = False
        if not _check_flash2(device, dtype, batch, seq_len, num_heads, head_dim):
            all_ok = False
        if not _check_flash3(device, dtype, batch, seq_len, num_heads, head_dim):
            all_ok = False
        if not _check_flash_sparse(device, dtype, batch, seq_len, num_heads, head_dim):
            all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
