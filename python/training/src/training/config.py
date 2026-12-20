"""The network's shape, kept free of torch so the commands that do not run the model need no torch."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

N_BUCKETS = 15


@dataclass(frozen=True)
class ModelConfig:
    """Everything that changes the network's shape; also the shipped `model_config.json`."""

    n_embeddings: int = 32_769
    """Vocabulary plus one padding row, which is the last."""
    embed_dim: int = 64
    trunk_dim: int = 288
    hidden: int = 384
    n_buckets: int = N_BUCKETS
    chunk_size: int = 256
    max_chunks: int = 8
    """Chunks per training window; the network accepts any count, but the encoder config records it."""
    dropout: float = 0.15
    spatial_dropout: float = 0.15

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Build a config from a checkpoint or JSON dict, falling back to defaults for omitted fields."""
        defaults = cls()
        return cls(
            n_embeddings=int(data.get("n_embeddings", defaults.n_embeddings)),
            embed_dim=int(data.get("embed_dim", defaults.embed_dim)),
            trunk_dim=int(data.get("trunk_dim", defaults.trunk_dim)),
            hidden=int(data.get("hidden", defaults.hidden)),
            n_buckets=int(data.get("n_buckets", defaults.n_buckets)),
            chunk_size=int(data.get("chunk_size", defaults.chunk_size)),
            max_chunks=int(data.get("max_chunks", defaults.max_chunks)),
            dropout=float(data.get("dropout", defaults.dropout)),
            spatial_dropout=float(data.get("spatial_dropout", defaults.spatial_dropout)),
        )

    @property
    def pad_id(self) -> int:
        """The id padding uses: the last embedding row."""
        return self.n_embeddings - 1

    def to_json_dict(self) -> dict[str, int]:
        """Return the fields the Rust `ConvLexConfig` reads."""
        keep = {"n_embeddings", "embed_dim", "trunk_dim", "hidden", "n_buckets"}
        return {k: v for k, v in asdict(self).items() if k in keep}
