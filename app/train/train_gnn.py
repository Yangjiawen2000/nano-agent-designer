"""Starter training entry point for graph models."""

from __future__ import annotations

import torch

from app.models.gnn import MolecularGNN


def main() -> None:
    model = MolecularGNN(node_dim=32, hidden_dim=128, output_dim=1)
    dummy_x = torch.randn(10, 32)
    output = model(dummy_x)
    print(f"Model output shape: {tuple(output.shape)}")


if __name__ == "__main__":
    main()

