"""The ConvLexV2 network, its 15-bucket chunk head, mixed head, and 3-class per-token head.

Two branches read the same token embeddings. The syntactic branch is four dilated depthwise
convolutions (dilations 1, 2, 4, 8 — 61-token receptive field) pooled per chunk; the lexical branch
is a width-2 convolution over overlapping token pairs. Each branch pools its chunks with tamed
reductions (bounded soft attention, mean, and standard deviation — no hard max OR-gate) into a
document logit and the document logit is their mean. Auxiliary heads emit 15-bucket per-chunk AI
fractions, per-chunk mixed-authorship logits, and 3-class per-token provenance logits (`human`,
`ai_assisted`, `ai`) for CRF decoding.

The Rust `ConvLex` in `crates/is-it-slop-model` mirrors this module parameter for parameter, so
the names of the submodules here are the keys of the exported safetensors file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional

if TYPE_CHECKING:
    from pathlib import Path

MASK_FILL = -1e4
"""What masked positions are filled with before a max or softmax; finite so empty rows stay finite."""

KERNEL = 5
DILATIONS = (1, 2, 4, 8)
POOL_SHORT = 31
POOL_LONG = 63
N_BUCKETS = 15
N_POS_CLASSES = 3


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


class SpatialDropout1d(nn.Module):
    """Drops whole embedding channels, the same ones for every position of a chunk."""

    def __init__(self, prob: float) -> None:
        """Build with the drop probability."""
        super().__init__()
        self.prob = prob

    def forward(self, x: Tensor) -> Tensor:
        """`x` is `[N, L, D]`."""
        if not self.training or self.prob <= 0.0:
            return x
        mask = torch.empty((x.size(0), 1, x.size(2)), device=x.device, dtype=x.dtype).bernoulli_(1.0 - self.prob)
        return x * mask * (1.0 / (1.0 - self.prob))


class TokenEmbedder(nn.Module):
    """Token embeddings, zeroed on padding."""

    def __init__(self, n_embeddings: int, embed_dim: int, pad_id: int, spatial_dropout: float) -> None:
        """Build the table; `pad_id` marks padding in the ids."""
        super().__init__()
        self.embed = nn.Embedding(n_embeddings, embed_dim)
        self.spatial_dropout = SpatialDropout1d(spatial_dropout)
        self.pad_id = pad_id

    def forward(self, flat: Tensor) -> tuple[Tensor, Tensor]:
        """Embed ids `[N, L]`; returns the embeddings `[N, L, D]` and which tokens are real `[N, L]`."""
        token_real = flat.ne(self.pad_id)
        h = self.embed(flat) * token_real.unsqueeze(-1).to(self.embed.weight.dtype)
        return self.spatial_dropout(h), token_real


class DSConvBlock(nn.Module):
    """A residual depthwise-separable convolution block: dilated, shift-invariant and cheap on CPU."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        """Build a block over `channels` with the given dilation."""
        super().__init__()
        pad = (KERNEL - 1) * dilation // 2
        self.norm = nn.LayerNorm(channels)
        self.dw = nn.Conv1d(channels, channels, KERNEL, padding=pad, dilation=dilation, groups=channels)
        self.pw1 = nn.Linear(channels, channels * 2)
        self.pw2 = nn.Linear(channels * 2, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask_f: Tensor) -> Tensor:
        """`x` is `[N, L, C]` and `mask_f` is `[N, L, 1]`."""
        h = self.norm(x) * mask_f
        h = self.dw(h.transpose(1, 2)).transpose(1, 2) * mask_f
        h = self.pw2(self.drop(functional.gelu(self.pw1(h))))
        return (x + self.drop(h)) * mask_f


class DistributionalChunkPool(nn.Module):
    """Pools the positions of each chunk from three views: attention, mean and max."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        """Build a pool from `in_dim` channels to a chunk vector of `out_dim`."""
        super().__init__()
        self.pos_attend = nn.Linear(in_dim, 1)
        self.proj = nn.Linear(in_dim * 3, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor, pos_real: Tensor, chunk_real: Tensor) -> Tensor:
        """`x` is `[N, L, D]`, `pos_real` `[N, L]` and `chunk_real` `[N]`, both bool; returns `[N, out]`."""
        safe_real = pos_real.clone()
        safe_real[:, 0] = True  # a fully padded chunk keeps one live slot so softmax and max stay finite
        not_real = ~safe_real

        w = functional.softmax(self.pos_attend(x).squeeze(-1).masked_fill(not_real, MASK_FILL), dim=1)
        attended = (x * w.unsqueeze(-1)).sum(dim=1)

        mf = pos_real.unsqueeze(-1).to(x.dtype)
        mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        peak = x.masked_fill(not_real.unsqueeze(-1), MASK_FILL).max(dim=1).values

        pooled = torch.cat([attended, mean, peak], dim=1) * chunk_real.unsqueeze(-1).to(x.dtype)
        return self.norm(functional.gelu(self.proj(pooled)))


def masked_window_mean(x: Tensor, mask_f: Tensor, window: int) -> Tensor:
    """Return the centered mean of `x` `[N, L, C]` over `window` positions, counting only real ones."""
    pad = window // 2
    total = functional.avg_pool1d((x * mask_f).transpose(1, 2), window, 1, pad, count_include_pad=True) * window
    count = functional.avg_pool1d(mask_f.transpose(1, 2), window, 1, pad, count_include_pad=True) * window
    return (total / count.clamp(min=1.0)).transpose(1, 2) * mask_f


def masked_window_max(x: Tensor, token_real: Tensor, mask_f: Tensor, window: int) -> Tensor:
    """Return the centered max of `x` `[N, L, C]` over `window` positions, ignoring padding."""
    safe = x.masked_fill(~token_real.unsqueeze(-1), MASK_FILL).transpose(1, 2)
    return functional.max_pool1d(safe, window, 1, window // 2).transpose(1, 2) * mask_f


def masked_chunk_std(x: Tensor, cmf: Tensor, mean: Tensor) -> Tensor:
    """Return the masked per-channel standard deviation over chunks `[B, C, D]`."""
    denom = cmf.sum(dim=1).clamp(min=1.0)
    var = (((x - mean.unsqueeze(1)) ** 2) * cmf).sum(dim=1) / denom
    return torch.sqrt(var.clamp(min=1e-6))


def soft_bucket_targets(f_ai: Tensor, n_buckets: int = N_BUCKETS, sigma: float = 0.75) -> Tensor:
    """Convert continuous `f_ai` in `[0, 1]` into a smooth unimodal probability distribution over `n_buckets`."""
    centers = torch.arange(n_buckets, device=f_ai.device, dtype=f_ai.dtype)
    pos = f_ai.clamp(0.0, 1.0).unsqueeze(-1) * (n_buckets - 1)
    logits = -0.5 * ((centers - pos) / sigma).pow(2)
    return functional.softmax(logits, dim=-1)


class ConvLex(nn.Module):
    """The document classifier with 15-bucket chunk, mixed, and 3-class per-token heads."""

    def __init__(self, config: ModelConfig) -> None:
        """Build the network for `config`."""
        super().__init__()
        self.config = config
        trunk, hidden, dropout = config.trunk_dim, config.hidden, config.dropout
        self.chunk_size = config.chunk_size
        self.pad_id = config.pad_id
        self.hidden = hidden
        self.trunk_dim = trunk
        self.n_buckets = config.n_buckets
        self.embedder = TokenEmbedder(config.n_embeddings, config.embed_dim, config.pad_id, config.spatial_dropout)

        # Syntactic branch.
        self.in_proj = nn.Linear(config.embed_dim, trunk)
        self.in_norm = nn.LayerNorm(trunk)
        self.blocks = nn.ModuleList([DSConvBlock(trunk, dilation, dropout) for dilation in DILATIONS])
        self.chunk_pool = DistributionalChunkPool(trunk, hidden)
        self.chunk_bucket_head = nn.Linear(hidden, config.n_buckets)
        self.chunk_mixed_head = nn.Linear(hidden, 1)
        self.doc_attend = nn.Linear(hidden, 1)
        self.doc_norm = nn.LayerNorm(3 * hidden)
        self.doc_drop = nn.Dropout(dropout)
        self.doc_head = nn.Linear(3 * hidden, 1)

        # Lexical branch: overlapping token pairs.
        self.lex_conv = nn.Conv1d(config.embed_dim, trunk, kernel_size=2, padding=0)
        self.lex_norm1 = nn.LayerNorm(trunk)
        self.lex_drop1 = nn.Dropout(dropout)
        self.lex_fc = nn.Linear(trunk, trunk)
        self.lex_chunk_norm = nn.LayerNorm(trunk * 2)
        self.lex_doc_norm = nn.LayerNorm(trunk * 4)
        self.lex_doc_drop = nn.Dropout(dropout)
        self.lex_head = nn.Linear(trunk * 4, 1)

        # Per-token 3-class head over [h_syn, mean31(h_syn), mean63(h_syn), mean31(h_lex), max31(h_lex)].
        self.pos_norm = nn.LayerNorm(trunk * 5)
        self.pos_fc = nn.Linear(trunk * 5, trunk)
        self.pos_drop = nn.Dropout(dropout)
        self.pos_head = nn.Linear(trunk, N_POS_CLASSES)

    def _transform_tokens(self, h_syn: Tensor, token_real: Tensor, mask_f: Tensor) -> Tensor:  # ruff: ignore[unused-self]
        """Extension hook run on syntactic token features before chunk pooling (identity in shipped ConvLex)."""
        del token_real, mask_f
        return h_syn

    def _transform_chunks(self, syn_chunk: Tensor, chunk_mask: Tensor) -> Tensor:  # ruff: ignore[unused-self]
        """Extension hook run on syntactic chunk vectors before document pooling (identity in shipped ConvLex)."""
        del chunk_mask
        return syn_chunk

    def encode_chunks(self, flat_ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Both branches over chunks `[N, L]`: syntactic and lexical chunk vectors, 3-class token logits and real chunks."""
        h_emb, token_real = self.embedder(flat_ids)
        chunk_real = token_real.any(dim=1)
        mask_f = token_real.unsqueeze(-1).to(h_emb.dtype)

        # Lexical branch over overlapping pairs; a pair is real if either token is.
        pair_real = token_real[:, :-1] | token_real[:, 1:]
        safe_pair = pair_real.clone()
        safe_pair[:, 0] = True
        pmf = pair_real.unsqueeze(-1).to(h_emb.dtype)
        lh = self.lex_conv(h_emb.transpose(1, 2)).transpose(1, 2)
        lh = self.lex_drop1(self.lex_norm1(functional.gelu(lh))) * pmf
        lh = functional.gelu(self.lex_fc(lh)) * pmf
        l_mean = lh.sum(dim=1) / pmf.sum(dim=1).clamp(min=1.0)
        l_max = lh.masked_fill(~safe_pair.unsqueeze(-1), MASK_FILL).max(dim=1).values
        lex_chunk = self.lex_chunk_norm(torch.cat([l_mean, l_max], dim=1) * chunk_real.unsqueeze(-1).to(lh.dtype))

        # Token t averages the pairs (t-1, t) and (t, t+1).
        lh_left = functional.pad(lh, (0, 0, 1, 0))
        lh_right = functional.pad(lh, (0, 0, 0, 1))
        p_left = functional.pad(pmf, (0, 0, 1, 0))
        p_right = functional.pad(pmf, (0, 0, 0, 1))
        h_lex_tok = (lh_left + lh_right) / (p_left + p_right).clamp(min=1.0) * mask_f

        # Syntactic branch.
        h_syn = functional.gelu(self.in_norm(self.in_proj(h_emb))) * mask_f
        for block in self.blocks:
            h_syn = block(h_syn, mask_f)
        h_syn = self._transform_tokens(h_syn, token_real, mask_f)
        syn_chunk = self.chunk_pool(h_syn, token_real, chunk_real)

        features = torch.cat(
            [
                h_syn,
                masked_window_mean(h_syn, mask_f, POOL_SHORT),
                masked_window_mean(h_syn, mask_f, POOL_LONG),
                masked_window_mean(h_lex_tok, mask_f, POOL_SHORT),
                masked_window_max(h_lex_tok, token_real, mask_f, POOL_SHORT),
            ],
            dim=-1,
        )
        pos_feat = self.pos_drop(functional.gelu(self.pos_fc(self.pos_norm(features))))
        pos_logits = self.pos_head(pos_feat) * mask_f
        return syn_chunk, lex_chunk, pos_logits, chunk_real

    def pool_docs(
        self, syn_chunk: Tensor, lex_chunk: Tensor, chunk_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pool chunk vectors `[B, C, *]` into doc, chunk-bucket, chunk-mixed and branch logits, plus the mask."""
        syn_chunk = self._transform_chunks(syn_chunk, chunk_mask)
        chunk_bucket_logits = self.chunk_bucket_head(syn_chunk)
        chunk_mixed_logits = self.chunk_mixed_head(syn_chunk).squeeze(-1)
        not_real = ~chunk_mask
        cmf = chunk_mask.unsqueeze(-1).to(syn_chunk.dtype)

        # Bounded soft attention avoids single-chunk OR-gate false positives on long human docs.
        raw_att = 2.0 * torch.tanh(0.5 * self.doc_attend(syn_chunk).squeeze(-1))
        w = functional.softmax(raw_att.masked_fill(not_real, MASK_FILL), dim=1)
        doc_attn = (syn_chunk * w.unsqueeze(-1)).sum(dim=1)
        doc_mean = (syn_chunk * cmf).sum(dim=1) / cmf.sum(dim=1).clamp(min=1.0)
        doc_std = masked_chunk_std(syn_chunk, cmf, doc_mean)
        syn_in = self.doc_drop(self.doc_norm(torch.cat([doc_attn, doc_mean, doc_std], dim=1)))
        syn_logits = self.doc_head(syn_in).squeeze(-1)

        lex_mean = (lex_chunk * cmf).sum(dim=1) / cmf.sum(dim=1).clamp(min=1.0)
        lex_std = masked_chunk_std(lex_chunk, cmf, lex_mean)
        lex_in = self.lex_doc_drop(self.lex_doc_norm(torch.cat([lex_mean, lex_std], dim=1)))
        lex_logits = self.lex_head(lex_in).squeeze(-1)

        branch_logits = torch.stack([syn_logits, lex_logits], dim=1)
        return 0.5 * (syn_logits + lex_logits), chunk_bucket_logits, chunk_mixed_logits, branch_logits, chunk_mask

    def forward(
        self, ids: Tensor, doc_chunk_idx: Tensor | None = None, chunk_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run the network.

        Either `ids` is `[B, C, L]`, or it is a flat pool of chunks `[N, L]` that `doc_chunk_idx`
        `[B, C]` gathers into documents under `chunk_mask` `[B, C]` (the packed training batches).

        Returns document logits `[B]`, chunk bucket logits `[B, C, n_buckets]`, chunk mixed logits
        `[B, C]`, branch logits `[B, 2]`, 3-class token logits (`[B, C, L, 3]` or `[N, L, 3]` when
        packed) and the chunk mask `[B, C]`.
        """
        if doc_chunk_idx is not None:
            if chunk_mask is None:
                msg = "packed batches need a chunk mask"
                raise ValueError(msg)
            flat_syn, flat_lex, flat_pos, _ = self.encode_chunks(ids)
            syn_chunk = flat_syn[doc_chunk_idx] * chunk_mask.unsqueeze(-1).to(flat_syn.dtype)
            lex_chunk = flat_lex[doc_chunk_idx] * chunk_mask.unsqueeze(-1).to(flat_lex.dtype)
            doc, buckets, mixed, branch, mask = self.pool_docs(syn_chunk, lex_chunk, chunk_mask)
            return doc, buckets, mixed, branch, flat_pos, mask

        b, c, length = ids.shape
        flat_syn, flat_lex, flat_pos, chunk_real = self.encode_chunks(ids.reshape(b * c, length))
        mask = chunk_real.reshape(b, c).clone()
        mask[:, 0] = True  # a document that tokenizes to nothing still needs one finite slot
        doc, buckets, mixed, branch, mask = self.pool_docs(
            flat_syn.reshape(b, c, self.hidden), flat_lex.reshape(b, c, self.trunk_dim * 2), mask
        )
        return doc, buckets, mixed, branch, flat_pos.reshape(b, c, length, N_POS_CLASSES), mask

    @classmethod
    def from_checkpoint(
        cls, checkpoint: Path, device: torch.device | str = "cpu", fallback: ModelConfig | None = None
    ) -> tuple[ConvLex, ModelConfig]:
        """Load a `ConvLex` checkpoint (either `{state_dict, config}` or a raw state dict) onto `device`."""
        raw = torch.load(checkpoint, map_location=device, weights_only=False)
        if isinstance(raw, Mapping) and "state_dict" in raw:
            state = raw["state_dict"]
            raw_cfg = raw.get("config")
            config = ModelConfig.from_dict(raw_cfg) if isinstance(raw_cfg, Mapping) else (fallback or ModelConfig())
        else:
            state = raw
            config = fallback or ModelConfig()
        model = cls(config).to(device)
        model.load_state_dict(state)
        model.eval()
        return model, config
