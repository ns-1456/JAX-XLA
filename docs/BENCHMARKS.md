# Benchmarks and experiments

This document describes the experiment design for **correctness**, **throughput**, and **memory** of attention kernels (JAX and Triton Flash 1/2/3 and block-sparse), and how to run the scripts and where results live.

## Experiment design

### Correctness

- **JAX**: Reference (dense) and Flash 1/2/3 (and optionally flash_sparse) are implemented in `src/attention.py`. You can add a small test comparing JAX reference vs JAX flash for a few shapes (max diff).
- **Triton**: In `kernels/check_correctness.py`, Triton Flash 1/2/3 and block-sparse **forward** (and Flash 1/2 **backward**) are compared to a PyTorch dense causal attention on the same inputs (same scale τ, causal). Criteria: max absolute error and relative error within tolerance (e.g. 1e-2 for forward, 1e-1 for backward).

### Throughput and memory

- **Time**: Median over N runs (e.g. 10) after warmup (e.g. 3) for forward and for backward separately (ms).
- **Throughput**: `batch * seq_len * num_heads` tokens per second (or tokens/s per head).
- **Memory**: Peak GPU memory (MB) during forward or backward, via `torch.cuda.max_memory_allocated()` (Triton); JAX device memory if feasible for JAX bench.

### Sweep (suggested)

- **seq_len**: 128, 256, 512, 1024, 2048 (and optionally 4096 if GPU allows).
- **batch**: 1, 2, 4, 8.
- **head_dim**: 64, 128 (and 32 if supported).
- **num_heads**: 4, 8.

Kernels: reference (dense), JAX flash1, flash2, flash3, flash_sparse; Triton flash1, flash2, flash3, flash_sparse. Same config (batch, seq_len, heads, head_dim) for fair comparison.

## Scripts

### Notebook (testing, correctness, benchmarks, plots)

From repo root, start Jupyter and open:

```bash
jupyter notebook notebooks/FlashAttention_Experiments.ipynb
```

The notebook runs: (1) Triton correctness checks vs dense reference, (2) Triton benchmark sweep (optional save to JSON), (3) JAX benchmark (optional), (4) efficiency plots from saved JSON. It also lists the equivalent CLI commands at the end.

### Correctness (Triton)

From repo root (with Triton deps: `pip install -e ".[triton]"`):

```bash
python -m kernels.check_correctness
```

Requires CUDA. Compares Triton Flash 1/2/3 and flash_sparse forward (and Flash 1/2 backward) to a PyTorch dense causal reference; prints max abs/rel error and exits 0/1.

### JAX benchmark

```bash
python -m benchmarks.run_attention_bench --out benchmarks/jax_results.json --seq-lengths 128 256 512 1024 --batch 2
```

Writes JSON with `kernel`, `batch`, `seq_len`, `num_heads`, `head_dim`, `median_ms`, `throughput_tokens_per_sec`. Kernels: reference, flash1, flash2, flash3, flash_sparse.

### Triton benchmark

```bash
python -m kernels.benchmark_triton --out benchmarks/triton_results.json --seq-lengths 128 256 512 1024 --batch-sizes 1 2 4 --head-dims 64 128
```

Requires CUDA. Writes JSON with `kernel`, `batch`, `seq_len`, `num_heads`, `head_dim`, `median_ms_fwd`, `median_ms_bwd`, `throughput_fwd`, `throughput_bwd`, `memory_mb`. Kernels: reference, flash1, flash2, flash3, flash_sparse.

### Run both and optionally merge

```bash
python -m benchmarks.run_all --jax-out benchmarks/jax_results.json --triton-out benchmarks/triton_results.json [--merge]
```

Runs JAX then Triton benchmark; with `--merge`, writes `benchmarks/all_results.json` (unified list with `backend` field).

### Plot efficiency

```bash
python -m benchmarks.plot_efficiency --jax benchmarks/jax_results.json --triton benchmarks/triton_results.json --out docs/efficiency.png
```

Or from a single merged file:

```bash
python -m benchmarks.plot_efficiency --all benchmarks/all_results.json --out docs/efficiency.png
```

Produces:

- Throughput (tokens/s) vs seq_len for each kernel (JAX and Triton).
- Bar chart of median time (ms) at a fixed seq_len for all kernels.

### Legacy JAX-only plot

```bash
python -m benchmarks.plot_flash_comparison --input benchmarks/attention_results.json --out docs/flash_comparison.png
```

## Where results and plots live

- **JSON**: `benchmarks/jax_results.json`, `benchmarks/triton_results.json`, optionally `benchmarks/all_results.json`.
- **Plots**: `docs/efficiency.png` (unified), `docs/flash_comparison.png` (JAX-only).
