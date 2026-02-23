"""
Benchmark Triton Flash kernels: time forward/backward, throughput, peak memory.
Outputs JSON compatible with JAX benchmark schema.

Usage: python -m kernels.benchmark_triton [--out ../benchmarks/triton_results.json] [--seq-lengths 128 256 512]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


def _run_one(
    kernel: str,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int = 3,
    repeat: int = 10,
) -> dict:
    scale = head_dim ** -0.5
    q = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype) * 0.1

    if kernel == "reference":
        from kernels.check_correctness import dense_causal_attention_forward
        o = dense_causal_attention_forward(q, k, v, scale=scale)
        torch.cuda.synchronize()
        times_fwd = []
        for _ in range(repeat):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            o = dense_causal_attention_forward(q, k, v, scale=scale)
            torch.cuda.synchronize()
            times_fwd.append(time.perf_counter() - t0)
        median_fwd_ms = sorted(times_fwd)[repeat // 2] * 1000
        memory_mb = torch.cuda.max_memory_allocated() / 2**20
        return {
            "kernel": kernel,
            "batch": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "median_ms_fwd": round(median_fwd_ms, 4),
            "median_ms_bwd": None,
            "throughput_fwd": round(batch * num_heads * seq_len / (median_fwd_ms / 1000), 2),
            "throughput_bwd": None,
            "memory_mb": round(memory_mb, 2),
        }

    if kernel == "flash1":
        from kernels.flash1_fwd import flash1_forward
        from kernels.flash1_bwd import flash1_backward
        for _ in range(warmup):
            o, L = flash1_forward(q, k, v, causal=True, scale=scale)
            dout = torch.randn_like(o, device=device, dtype=dtype)
            flash1_backward(dout, q, k, v, o, L, causal=True, scale=scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_fwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            o, L = flash1_forward(q, k, v, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_fwd.append(time.perf_counter() - t0)
        dout = torch.randn_like(o, device=device, dtype=dtype)
        times_bwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            flash1_backward(dout, q, k, v, o, L, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_bwd.append(time.perf_counter() - t0)
        median_fwd_ms = sorted(times_fwd)[repeat // 2] * 1000
        median_bwd_ms = sorted(times_bwd)[repeat // 2] * 1000
        memory_mb = torch.cuda.max_memory_allocated() / 2**20
        tokens = batch * num_heads * seq_len
        return {
            "kernel": kernel,
            "batch": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "median_ms_fwd": round(median_fwd_ms, 4),
            "median_ms_bwd": round(median_bwd_ms, 4),
            "throughput_fwd": round(tokens / (median_fwd_ms / 1000), 2),
            "throughput_bwd": round(tokens / (median_bwd_ms / 1000), 2),
            "memory_mb": round(memory_mb, 2),
        }

    if kernel == "flash2":
        from kernels.flash2_fwd import flash2_forward
        from kernels.flash2_bwd import flash2_backward
        for _ in range(warmup):
            o, L = flash2_forward(q, k, v, causal=True, scale=scale)
            dout = torch.randn_like(o, device=device, dtype=dtype)
            flash2_backward(dout, q, k, v, o, L, causal=True, scale=scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_fwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            o, L = flash2_forward(q, k, v, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_fwd.append(time.perf_counter() - t0)
        dout = torch.randn_like(o, device=device, dtype=dtype)
        times_bwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            flash2_backward(dout, q, k, v, o, L, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_bwd.append(time.perf_counter() - t0)
        median_fwd_ms = sorted(times_fwd)[repeat // 2] * 1000
        median_bwd_ms = sorted(times_bwd)[repeat // 2] * 1000
        memory_mb = torch.cuda.max_memory_allocated() / 2**20
        tokens = batch * num_heads * seq_len
        return {
            "kernel": kernel,
            "batch": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "median_ms_fwd": round(median_fwd_ms, 4),
            "median_ms_bwd": round(median_bwd_ms, 4),
            "throughput_fwd": round(tokens / (median_fwd_ms / 1000), 2),
            "throughput_bwd": round(tokens / (median_bwd_ms / 1000), 2),
            "memory_mb": round(memory_mb, 2),
        }

    if kernel == "flash3":
        from kernels import flash3_forward, flash3_backward
        for _ in range(warmup):
            o, L = flash3_forward(q, k, v, causal=True, scale=scale)
            dout = torch.randn_like(o, device=device, dtype=dtype)
            flash3_backward(dout, q, k, v, o, L, causal=True, scale=scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_fwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            o, L = flash3_forward(q, k, v, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_fwd.append(time.perf_counter() - t0)
        dout = torch.randn_like(o, device=device, dtype=dtype)
        times_bwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            flash3_backward(dout, q, k, v, o, L, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_bwd.append(time.perf_counter() - t0)
        median_fwd_ms = sorted(times_fwd)[repeat // 2] * 1000
        median_bwd_ms = sorted(times_bwd)[repeat // 2] * 1000
        memory_mb = torch.cuda.max_memory_allocated() / 2**20
        tokens = batch * num_heads * seq_len
        return {
            "kernel": kernel,
            "batch": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "median_ms_fwd": round(median_fwd_ms, 4),
            "median_ms_bwd": round(median_bwd_ms, 4),
            "throughput_fwd": round(tokens / (median_fwd_ms / 1000), 2),
            "throughput_bwd": round(tokens / (median_bwd_ms / 1000), 2),
            "memory_mb": round(memory_mb, 2),
        }

    if kernel == "flash_sparse":
        from kernels.flash_sparse_fwd import flash_sparse_forward
        for _ in range(warmup):
            flash_sparse_forward(q, k, v, causal=True, scale=scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_fwd = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            flash_sparse_forward(q, k, v, causal=True, scale=scale)
            torch.cuda.synchronize()
            times_fwd.append(time.perf_counter() - t0)
        median_fwd_ms = sorted(times_fwd)[repeat // 2] * 1000
        memory_mb = torch.cuda.max_memory_allocated() / 2**20
        tokens = batch * num_heads * seq_len
        return {
            "kernel": kernel,
            "batch": batch,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "median_ms_fwd": round(median_fwd_ms, 4),
            "median_ms_bwd": None,
            "throughput_fwd": round(tokens / (median_fwd_ms / 1000), 2),
            "throughput_bwd": None,
            "memory_mb": round(memory_mb, 2),
        }

    raise ValueError(f"Unknown kernel {kernel}")


def run_bench(
    seq_lengths: list[int] = (128, 256, 512, 1024),
    batch_sizes: list[int] = (1, 2, 4),
    head_dims: list[int] = (64, 128),
    num_heads: int = 4,
    kernels: list[str] = ("reference", "flash1", "flash2", "flash3", "flash_sparse"),
    warmup: int = 3,
    repeat: int = 10,
    device: torch.device | None = None,
) -> list[dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return []
    dtype = torch.float16
    results = []
    for batch in batch_sizes:
        for seq_len in seq_lengths:
            for head_dim in head_dims:
                for kernel in kernels:
                    try:
                        r = _run_one(kernel, batch, seq_len, num_heads, head_dim, device, dtype, warmup=warmup, repeat=repeat)
                        results.append(r)
                    except Exception as e:
                        results.append({
                            "kernel": kernel,
                            "batch": batch,
                            "seq_len": seq_len,
                            "num_heads": num_heads,
                            "head_dim": head_dim,
                            "error": str(e),
                        })
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Triton Flash kernels")
    p.add_argument("--out", type=Path, default=Path("benchmarks/triton_results.json"))
    p.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--head-dims", type=int, nargs="+", default=[64, 128])
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--kernels", type=str, nargs="+", default=["reference", "flash1", "flash2", "flash3", "flash_sparse"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=10)
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available, skipping Triton benchmark", file=sys.stderr)
        sys.exit(0)

    results = run_bench(
        seq_lengths=args.seq_lengths,
        batch_sizes=args.batch_sizes,
        head_dims=args.head_dims,
        num_heads=args.num_heads,
        kernels=args.kernels,
        warmup=args.warmup,
        repeat=args.repeat,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} runs to {args.out}")


if __name__ == "__main__":
    main()
