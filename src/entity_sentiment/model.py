from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class TargetClassifier(nn.Module):
    """NB05 target-aware classifier with CLS + entity-span pooling."""

    def __init__(self, ckpt: str, pool: str = "cls+span", n: int = 3, drop: float = 0.1) -> None:
        super().__init__()

        if pool not in {"cls", "cls+span"}:
            raise ValueError("pool must be 'cls' or 'cls+span'.")

        # Keep the exact attribute names used by the NB05 checkpoint.
        self.enc = AutoModel.from_pretrained(ckpt, local_files_only=True)

        hidden_size = self.enc.config.hidden_size
        self.pool = pool
        self.drop = nn.Dropout(drop)

        self.head = nn.Linear(hidden_size * (2 if pool == "cls+span" else 1), n)

    def forward(self, ids: torch.Tensor, att: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:

        hs = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        cls = hs[:, 0]
        if self.pool == "cls":
            feat = cls
        else:
            mask = sp.unsqueeze(-1).to(hs.dtype)

            span = ((hs * mask).sum(dim = 1) / mask.sum(dim=1).clamp(min=1.0))

            feat = torch.cat([cls, span], dim=-1)
        return self.head(self.drop(feat))
