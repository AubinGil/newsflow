"""SASRec user tower with ID, content, and hybrid article towers."""
from __future__ import annotations

import torch
from torch import nn


class ItemEncoder(nn.Module):
    """Map item IDs to model-space vectors."""

    def __init__(
        self,
        num_items: int,
        model_dim: int,
        variant: str = "content",
        content_embeddings: torch.Tensor | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if variant not in {"id", "content", "hybrid"}:
            raise ValueError(f"unknown variant: {variant}")
        if variant != "id" and content_embeddings is None:
            raise ValueError(f"{variant} requires content embeddings")
        self.variant = variant
        self.id_embedding = (
            nn.Embedding(num_items + 1, model_dim, padding_idx=0)
            if variant in {"id", "hybrid"}
            else None
        )
        if content_embeddings is not None:
            if content_embeddings.shape[0] != num_items + 1:
                raise ValueError("content matrix must include a row for padding")
            self.register_buffer("content_embeddings", content_embeddings, persistent=False)
            input_dim = content_embeddings.shape[1]
            self.content_projection = nn.Sequential(
                nn.Linear(input_dim, model_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(model_dim, model_dim),
                nn.LayerNorm(model_dim),
            )
        else:
            self.content_embeddings = None
            self.content_projection = None
        self.output_norm = nn.LayerNorm(model_dim)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        pieces = []
        if self.content_projection is not None:
            pieces.append(self.content_projection(self.content_embeddings[item_ids]))
        if self.id_embedding is not None:
            pieces.append(self.id_embedding(item_ids))
        result = torch.stack(pieces).sum(0) if len(pieces) > 1 else pieces[0]
        return self.output_norm(result)


class SASRec(nn.Module):
    """Causal Transformer user tower scored against an item tower."""

    def __init__(
        self,
        num_items: int,
        max_len: int = 50,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        variant: str = "content",
        content_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.max_len = max_len
        self.item_encoder = ItemEncoder(
            num_items, model_dim, variant, content_embeddings, dropout
        )
        self.position_embedding = nn.Embedding(max_len, model_dim)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(model_dim)
        )

    def encode_user(self, item_ids: torch.Tensor) -> torch.Tensor:
        if item_ids.ndim != 2 or item_ids.shape[1] > self.max_len:
            raise ValueError("expected [batch, length] with length <= max_len")
        batch, length = item_ids.shape
        positions = torch.arange(length, device=item_ids.device).expand(batch, length)
        hidden = self.item_encoder(item_ids) + self.position_embedding(positions)
        hidden = self.input_dropout(hidden)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=item_ids.device),
            diagonal=1,
        )
        return self.backbone(
            hidden, mask=causal_mask, src_key_padding_mask=item_ids.eq(0)
        )

    def sampled_logits(
        self, input_ids: torch.Tensor, candidate_ids: torch.Tensor
    ) -> torch.Tensor:
        """Score [B,L] states against [B,L,C] candidates."""
        users = self.encode_user(input_ids)
        candidates = self.item_encoder(candidate_ids)
        return torch.einsum("bld,blcd->blc", users, candidates)


