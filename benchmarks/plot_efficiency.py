"""
Read JAX and/or Triton benchmark JSON; plot throughput vs seq_len and optional memory/bar charts.

Usage: python -m benchmarks.plot_efficiency [--jax benchmarks/jax_results.json] [--triton benchmarks/triton_results.json] [--out docs/efficiency.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def normalize_row(r: dict) -> dict:
    """Unify schema: kernel, backend?, seq_len, median_ms_fwd, throughput_fwd, memory_mb?."""
    out = dict(r)
    if "throughput_tokens_per_sec" in out and "throughput_fwd" not in out:
        out["throughput_fwd"] = out["throughput_tokens_per_sec"]
    if "median_ms" in out and "median_ms_fwd" not in out:
        out["median_ms_fwd"] = out["median_ms"]
    return out


def plot_efficiency(
    results: list[dict],
    out: Path,
    title: str = "Attention efficiency",
) -> None:
    results = [normalize_row(r) for r in results if r.get("error") is None]
    if not results:
        print("No valid results to plot")
        return

    kernels = sorted({f"{r.get('backend', 'jax')}/{r['kernel']}" for r in results})
    seq_lens = sorted({r["seq_len"] for r in results})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Throughput (tokens/s) vs seq_len
    ax = axes[0]
    for k in kernels:
        xs, ys = [], []
        for sl in seq_lens:
            r = next((x for x in results if f"{x.get('backend', 'jax')}/{x['kernel']}" == k and x["seq_len"] == sl), None)
            if r and r.get("throughput_fwd") is not None:
                xs.append(sl)
                ys.append(r["throughput_fwd"])
        if xs:
            ax.plot(xs, ys, marker="o", label=k)
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_title("Throughput vs seq_len")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Bar: median time (ms) at fixed seq_len (e.g. max or 512)
    ax = axes[1]
    fixed_sl = max(seq_lens) if seq_lens else 512
    vals = []
    labels = []
    for k in kernels:
        r = next((x for x in results if f"{x.get('backend', 'jax')}/{x['kernel']}" == k and x["seq_len"] == fixed_sl), None)
        if r and r.get("median_ms_fwd") is not None:
            vals.append(r["median_ms_fwd"])
            labels.append(k)
    if vals:
        ax.bar(range(len(labels)), vals, tick_label=labels, rotation=45, ha="right")
    ax.set_ylabel("Median time (ms)")
    ax.set_title(f"Runtime at seq_len={fixed_sl}")
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(title)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--jax", type=Path, default=Path("benchmarks/jax_results.json"))
    p.add_argument("--triton", type=Path, default=Path("benchmarks/triton_results.json"))
    p.add_argument("--all", type=Path, default=None, help="Single merged JSON (e.g. all_results.json)")
    p.add_argument("--out", type=Path, default=Path("docs/efficiency.png"))
    p.add_argument("--title", type=str, default="Attention efficiency")
    args = p.parse_args()

    results = []
    if args.all and args.all.exists():
        results = load_json(args.all)
    else:
        if args.jax.exists():
            data = load_json(args.jax)
            for r in data:
                r["backend"] = "jax"
            results.extend(data)
        if args.triton.exists():
            data = load_json(args.triton)
            for r in data:
                r["backend"] = "triton"
            results.extend(data)

    if not results:
        print("No input JSON found. Run benchmarks first.")
        return 1
    plot_efficiency(results, args.out, title=args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
