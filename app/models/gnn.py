"""Graph neural network model placeholders built for PyTorch Geometric."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool


class MolecularGNN(nn.Module):
    """Minimal graph model scaffold for molecular property prediction."""

    def __init__(self, node_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.encoder(x)
        if batch is not None:
            hidden = global_mean_pool(hidden, batch)
        return self.head(hidden)

