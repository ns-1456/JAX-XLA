# Technical write-up (stub)

*Fill in after implementation: architecture choices, tensor sharding across devices, XLA throughput and scaling.*

## Distributed training

We use a 2D mesh with axes `('data', 'model')`. Total devices = `data_axis * model_axis` (e.g. 2×2 = 4).

- **Params:** Each weight array is sharded along the model axis: 2D weights use `PartitionSpec("model", None)` (first dimension split across devices), 1D use `PartitionSpec("model")`. See `_param_spec` in `src/distributed.py`.
- **Batch:** Input batch shape `(B, S)` is sharded along the data axis: `PartitionSpec("data", None)` so each device gets a slice of the batch.
- **Step:** `make_run_step(cfg, mesh_config)` returns a `jax.jit`-compiled function `(state, batch) -> (state, loss)` with `in_shardings` / `out_shardings` matching the above. Optimizer state is replicated (`P()`).
- **Init:** `init_state(cfg, mesh_config, key)` builds params via `model.init_params`, creates optimizer state, and `device_put`s both with the correct `NamedSharding` so the first `run_step` call does not need a full replicate.

## Efficiency and benchmarks

- **Triton kernels**: Flash 1 (Alg 2 fwd, Alg 4 bwd), Flash 2 (Alg 1 fwd, Alg 2 bwd), Flash 3 (Alg 1/2/4 fwd, Alg 3 bwd—same block recurrence as FA2; dedicated `flash3_fwd.py` and `flash3_bwd.py` cite the FA3 pseudocode; producer-consumer/WGMMA/pipelining are not modeled in Triton), and block-sparse (Alg 5) are implemented as Triton kernels in `kernels/`, following the pseudocode in `FlashAttentions_PseudoCode.txt`. They are called from PyTorch (no JAX–Triton in scope); the JAX model stays separate; Triton is used for standalone benchmarking and efficiency comparison.
- **Comparison**: A unified experiment design compares JAX attention (reference, flash1, flash2, flash3, flash_sparse) and Triton attention (same variants) on the same configs (batch, seq_len, num_heads, head_dim). Metrics: median forward/backward time (ms), throughput (tokens/s), and peak GPU memory (MB). Scripts: `benchmarks/run_attention_bench.py` (JAX), `kernels/benchmark_triton.py` (Triton), `benchmarks/run_all.py` (both), `benchmarks/plot_efficiency.py` (throughput vs seq_len, bar charts). See `docs/BENCHMARKS.md` for how to run and where results/plots live.
- **Takeaway**: Triton kernels typically achieve higher throughput at long sequence lengths due to fused, memory-efficient implementations; JAX is sufficient for small/medium sequences and keeps the stack unified. Block-sparse is beneficial when applicable (e.g. local or structured sparsity).
