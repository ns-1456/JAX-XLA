"""
Read attention benchmark JSON and plot kernel comparison (e.g. time vs seq_len, or bar by kernel).

Usage: python -m benchmarks.plot_flash_comparison [--input benchmarks/attention_results.json] [--out docs/flash_comparison.png]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def plot_comparison(results: list[dict], out: Path) -> None:
    """Bar chart: median_ms per (kernel, seq_len); and/or line plot throughput vs seq_len."""
    kernels = sorted({r["kernel"] for r in results})
    seq_lens = sorted({r["seq_len"] for r in results})
    batch = results[0]["batch"] if results else 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: median time (ms) by kernel and seq_len
    x = range(len(seq_lens))
    width = 0.2
    for i, kernel in enumerate(kernels):
        vals = []
        for sl in seq_lens:
            r = next((x for x in results if x["kernel"] == kernel and x["seq_len"] == sl), None)
            vals.append(r["median_ms"] if r else 0)
        ax1.bar([xi + i * width for xi in x], vals, width=width, label=kernel)
    ax1.set_xticks([xi + width * 1.5 for xi in x])
    ax1.set_xticklabels(seq_lens)
    ax1.set_xlabel("Sequence length")
    ax1.set_ylabel("Median time (ms)")
    ax1.set_title("Attention kernel runtime")
    ax1.legend()

    # Right: throughput (tokens/s) vs seq_len, one line per kernel
    for kernel in kernels:
        xs = []
        ys = []
        for sl in seq_lens:
            r = next((x for x in results if x["kernel"] == kernel and x["seq_len"] == sl), None)
            if r:
                xs.append(sl)
                ys.append(r["throughput_tokens_per_sec"])
        if xs:
            ax2.plot(xs, ys, marker="o", label=kernel)
    ax2.set_xlabel("Sequence length")
    ax2.set_ylabel("Throughput (tokens/s)")
    ax2.set_title("Attention throughput")
    ax2.legend()

    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("benchmarks/attention_results.json"))
    p.add_argument("--out", type=Path, default=Path("docs/flash_comparison.png"))
    args = p.parse_args()

    if not args.input.exists():
        print(f"Run benchmarks first: python -m benchmarks.run_attention_bench --out {args.input}")
        return
    results = load_results(args.input)
    plot_comparison(results, args.out)


if __name__ == "__main__":
    main()
