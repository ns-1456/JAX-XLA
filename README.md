# JAX Mini-LLM

Decoder-only Transformer from scratch in JAX/XLA: RoPE, multi-head attention, SwiGLU, with distributed training (`pjit`) and Flash Attention 1/2/3 kernels.

## Setup

```bash
pip install -e .
```

For GPU: use `jax[cuda12]` (or `jax[cuda11]`). See [JAX installation](https://github.com/google/jax#installation).

## Layout

- **src/** — model, attention (reference + Flash 1/2/3), RoPE, FFN, config, distributed training
- **benchmarks/** — attention kernel timing and Flash comparison plots
- **scripts/** — `train.py` entrypoint
- **docs/** — technical write-up, style guide

## Run

- **Train (synthetic batch, pjit):** `python -m scripts.train`
- **Benchmark attention kernels:** `python -m benchmarks.run_attention_bench`
- **Plot Flash comparison:** `python -m benchmarks.plot_flash_comparison` (after running the bench)

Code style: see `docs/STYLE.md`.
