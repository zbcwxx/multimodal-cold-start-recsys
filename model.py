from __future__ import annotations

import torch
import torch.nn as nn


class MultimodalRecommender(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        text_dim: int,
        image_dim: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

        self.image_encoder = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

        fusion_in_dim = embedding_dim * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        text_vecs: torch.Tensor,
        image_vecs: torch.Tensor,
    ) -> torch.Tensor:
        user_e = self.user_embedding(user_ids)
        item_e = self.item_embedding(item_ids)
        text_e = self.text_encoder(text_vecs)
        image_e = self.image_encoder(image_vecs)

        fused = torch.cat([user_e, item_e, text_e, image_e], dim=-1)
        logits = self.fusion(fused).squeeze(-1)
        return logits
