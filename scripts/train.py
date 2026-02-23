"""
Training entrypoint: load config, init state, run distributed step loop (synthetic batch).

Usage: python -m scripts.train
"""

import jax
import jax.numpy as jnp

from src.config import default_model_config, default_mesh_config, MeshConfig
from src.distributed import create_mesh, init_state, make_run_step


def main():
    cfg = default_model_config()
    mesh_config = default_mesh_config()
    n = jax.device_count()
    if n < mesh_config.data_axis * mesh_config.model_axis:
        mesh_config = MeshConfig(data_axis=min(n, 2), model_axis=max(1, n // 2))
    key = jax.random.PRNGKey(42)

    state = init_state(cfg, mesh_config, key)
    run_step = make_run_step(cfg, mesh_config)

    # Synthetic batch: (B, S) int token ids; shard along data axis
    B, S = 4, 32
    batch = jax.random.randint(key, (B, S), 0, cfg.vocab_size)
    mesh = create_mesh(mesh_config)
    with mesh:
        batch = jax.device_put(batch, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None)))

    for step in range(3):
        state, loss = run_step(state, batch)
        print(f"step {step + 1} loss {float(loss):.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
