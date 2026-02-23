"""
2D mesh (data × model), pjit-wrapped step, and sharded init.

Params: linear-like weights sharded along the model axis, PartitionSpec("model", None)
  (first dim of each param array is split across model_axis devices).
Batch: batch dim sharded along the data axis, PartitionSpec("data", None) for (B, S).
"""

import jax
import jax.numpy as jnp
import optax
from jax.sharding import Mesh, PartitionSpec as P
from jax.experimental import mesh_utils

from src.config import ModelConfig, MeshConfig
from src import model


def create_mesh(mesh_config: MeshConfig) -> Mesh:
    """Build 2D device mesh with axes ('data', 'model')."""
    shape = (mesh_config.data_axis, mesh_config.model_axis)
    devices = mesh_utils.create_device_mesh(shape)
    return Mesh(devices, ("data", "model"))


def _param_spec(leaf: jax.Array):
    """Shard first dim along model axis; 1D -> P('model'), 2D -> P('model', None)."""
    if leaf.ndim == 2:
        return P("model", None)
    if leaf.ndim == 1:
        return P("model")
    return P()


def _opt_spec(_leaf):
    """Optimizer state: replicated."""
    return P()


def _state_spec(params, opt_state):
    return (jax.tree_util.tree_map(_param_spec, params), jax.tree_util.tree_map(_opt_spec, opt_state))


def _batch_spec():
    return P("data", None)


def cross_entropy(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Next-token CE; logits (B, S, V), targets (B, S) int."""
    B, S, V = logits.shape
    logits_flat = logits[:, :-1].reshape(-1, V)
    targets_flat = targets[:, 1:].reshape(-1)
    one_hot = jax.nn.one_hot(targets_flat, V)
    log_p = jax.nn.log_softmax(logits_flat, axis=-1)
    return -jnp.sum(one_hot * log_p) / (B * (S - 1))


def _step(state, batch, cfg: ModelConfig):
    params, opt_state = state
    logits = model.forward(params, batch, cfg)
    loss = cross_entropy(logits, batch)
    grads = jax.grad(lambda p: cross_entropy(model.forward(p, batch, cfg), batch))(params)
    updates, new_opt_state = _optimizer(cfg).update(grads, opt_state)
    new_params = optax.apply_updates(params, updates)
    return (new_params, new_opt_state), loss


def _optimizer(cfg: ModelConfig):
    return optax.adamw(1e-4, weight_decay=0.01)


def init_state(cfg: ModelConfig, mesh_config: MeshConfig, key: jax.Array):
    """Initial params (from model) and opt_state with sharding applied."""
    params = model.init_params(cfg, key)
    opt = _optimizer(cfg)
    opt_state = opt.init(params)

    mesh = create_mesh(mesh_config)
    param_sharding = jax.tree_util.tree_map(
        lambda leaf: jax.sharding.NamedSharding(mesh, _param_spec(leaf)), params
    )
    opt_sharding = jax.tree_util.tree_map(
        lambda _: jax.sharding.NamedSharding(mesh, P()), opt_state
    )

    with mesh:
        params = jax.device_put(params, param_sharding)
        opt_state = jax.device_put(opt_state, opt_sharding)

    return (params, opt_state)


def make_run_step(cfg: ModelConfig, mesh_config: MeshConfig):
    """Return a pjit-compiled step (state, batch) -> (state, loss). cfg is closed over."""
    mesh = create_mesh(mesh_config)

    def step(state, batch):
        return _step(state, batch, cfg)

    # Build in_shardings from a dummy state to get the tree of specs
    key = jax.random.PRNGKey(0)
    dummy_params = model.init_params(cfg, key)
    dummy_opt = _optimizer(cfg).init(dummy_params)
    state_spec = _state_spec(dummy_params, dummy_opt)
    batch_spec = _batch_spec()

    with mesh:
        run_step = jax.jit(
            step,
            in_shardings=(state_spec, batch_spec),
            out_shardings=(state_spec, None),
        )
    return run_step
