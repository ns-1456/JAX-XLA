# Code style

Minimal structure, code as craft.

## Structure

- **One clear idea per file.** `rope.py` = RoPE only; `attention.py` = attention kernels and interface.
- **Public API in `src/__init__.py`.** Export only what callers need: model, `run_step`, attention kernels.

## Style

- **No noise.** Avoid redundant comments and type hints that repeat the name. Prefer names and one-line docstrings.
- **Composition over inheritance.** Small pure functions (e.g. `apply_rope(q, k, cos, sin)`), composed in `model.py`.
- **Explicit over implicit.** Pass `seq_len`, `head_dim` where it matters; no magic globals.
- **Whitespace and rhythm.** Single blank line between logical blocks; align related assignments or args when it reads better.

## Conventions

- JAX-first: pure functions, `jax.jit`/`pjit` at the boundary.
- Config in one place: `src/config.py` (ModelConfig, mesh shape).
