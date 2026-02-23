"""Single source of truth for model and mesh; no CLI here."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    hidden_size: int
    num_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int
    ffn_mult: int = 4

    @property
    def ffn_size(self) -> int:
        return self.hidden_size * self.ffn_mult


@dataclass(frozen=True)
class MeshConfig:
    """2D mesh: data_axis × model_axis. Total devices = data_axis * model_axis."""

    data_axis: int
    model_axis: int


def default_model_config() -> ModelConfig:
    return ModelConfig(
        num_layers=6,
        hidden_size=256,
        num_heads=4,
        head_dim=64,
        vocab_size=32_768,
        max_seq_len=512,
        ffn_mult=4,
    )


def default_mesh_config() -> MeshConfig:
    return MeshConfig(data_axis=2, model_axis=2)
