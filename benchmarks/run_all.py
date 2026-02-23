"""
Run JAX and Triton benchmarks, write jax_results.json and triton_results.json.
Optionally merge into all_results.json.

Usage: python -m benchmarks.run_all [--jax-out benchmarks/jax_results.json] [--triton-out benchmarks/triton_results.json] [--merge]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Run JAX and Triton attention benchmarks")
    p.add_argument("--jax-out", type=Path, default=Path("benchmarks/jax_results.json"))
    p.add_argument("--triton-out", type=Path, default=Path("benchmarks/triton_results.json"))
    p.add_argument("--merge", action="store_true", help="Merge results into benchmarks/all_results.json")
    p.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--batch", type=int, default=2)
    args = p.parse_args()

    repo = Path(__file__).resolve().parent.parent
    args.jax_out.parent.mkdir(parents=True, exist_ok=True)

    # JAX benchmark
    cmd_jax = [
        sys.executable, "-m", "benchmarks.run_attention_bench",
        "--out", str(args.jax_out),
        "--seq-lengths", *map(str, args.seq_lengths),
        "--batch", str(args.batch),
    ]
    r = subprocess.run(cmd_jax, cwd=repo)
    if r.returncode != 0:
        print("JAX benchmark failed", file=sys.stderr)
        return r.returncode
    print(f"Wrote {args.jax_out}")

    # Triton benchmark (optional; may skip if no CUDA)
    cmd_triton = [
        sys.executable, "-m", "kernels.benchmark_triton",
        "--out", str(args.triton_out),
        "--seq-lengths", *map(str, args.seq_lengths),
        "--batch-sizes", str(args.batch),
        "--num-heads", "4",
    ]
    r = subprocess.run(cmd_triton, cwd=repo)
    if r.returncode != 0:
        print("Triton benchmark failed or skipped (no CUDA)", file=sys.stderr)
    else:
        print(f"Wrote {args.triton_out}")

    if args.merge:
        all_results = []
        if args.jax_out.exists():
            jax_data = json.loads(args.jax_out.read_text())
            for row in jax_data:
                row["backend"] = "jax"
                row["median_ms_fwd"] = row.get("median_ms")
                row["throughput_fwd"] = row.get("throughput_tokens_per_sec")
            all_results.extend(jax_data)
        if args.triton_out.exists():
            triton_data = json.loads(args.triton_out.read_text())
            for row in triton_data:
                if "error" not in row:
                    row["backend"] = "triton"
                    row["throughput_tokens_per_sec"] = row.get("throughput_fwd")
            all_results.extend(triton_data)
        out = repo / "benchmarks" / "all_results.json"
        out.write_text(json.dumps(all_results, indent=2))
        print(f"Wrote {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
