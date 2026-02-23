"""
Benchmark attention kernels (reference, flash1, flash2, flash3) and write JSON results.

Usage: python -m benchmarks.run_attention_bench [--out results.json] [--seq-lengths 128 256 512]
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from src.attention import attention


def run_bench(
    batch: int = 2,
    num_heads: int = 4,
    head_dim: int = 64,
    seq_lengths: list[int] = (128, 256, 512),
    kernels: list[str] = ("reference", "flash1", "flash2", "flash3", "flash_sparse"),
    warmup: int = 3,
    repeat: int = 10,
) -> list[dict]:
    """Run jit-compiled attention for each (kernel, seq_len), return list of result dicts."""
    results = []
    for seq_len in seq_lengths:
        for kernel in kernels:
            q = jnp.ones((batch, num_heads, seq_len, head_dim))
            k = jnp.ones((batch, num_heads, seq_len, head_dim))
            v = jnp.ones((batch, num_heads, seq_len, head_dim))
            mask = None

            fn = jax.jit(lambda q, k, v, m: attention(q, k, v, m, kernel=kernel))
            fn(q, k, v, mask)  # compile
            for _ in range(warmup):
                fn(q, k, v, mask)
            jax.block_until_ready(fn(q, k, v, mask))

            times = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                out = fn(q, k, v, mask)
                jax.block_until_ready(out)
                times.append(time.perf_counter() - t0)
            median_ms = (sorted(times)[repeat // 2]) * 1000
            tokens_per_step = batch * seq_len
            throughput = tokens_per_step / (median_ms / 1000) if median_ms > 0 else 0
            results.append({
                "kernel": kernel,
                "batch": batch,
                "seq_len": seq_len,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "median_ms": round(median_ms, 4),
                "throughput_tokens_per_sec": round(throughput, 2),
            })
    return results


def main():
    p = argparse.ArgumentParser(description="Benchmark attention kernels")
    p.add_argument("--out", type=Path, default=Path("benchmarks/attention_results.json"))
    p.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=10)
    args = p.parse_args()

    results = run_bench(seq_lengths=args.seq_lengths, warmup=args.warmup, repeat=args.repeat, batch=args.batch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} runs to {args.out}")


if __name__ == "__main__":
    main()
