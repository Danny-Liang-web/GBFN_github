"""GBFN model definition.

This is the best GBFN variant used in the manuscript: two MLP encoders,
a single dimension-wise complementary gate, and an MLP prediction head for
continuous IC50 prediction.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn


def make_mlp(input_dim: int, units: Sequence[int], dropout: float) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    dim = input_dim
    for width in units:
        layers.extend([
            nn.Linear(dim, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
        ])
        dim = width
    return nn.Sequential(*layers), dim


def make_head(input_dim: int, units: Iterable[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = input_dim
    for width in units:
        layers.extend([
            nn.Linear(dim, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
        ])
        dim = width
    layers.append(nn.Linear(dim, 1))
    return nn.Sequential(*layers)


class GBFN(nn.Module):
    """Gated Bimodal Fusion Network for drug-cell IC50 prediction."""

    def __init__(
        self,
        drug_dim: int = 768,
        cell_dim: int = 643,
        drug_units: Sequence[int] = (1024, 512, 256),
        cell_units: Sequence[int] = (1024, 512, 256),
        head_units: Sequence[int] = (512, 256, 128),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.drug_net, drug_latent_dim = make_mlp(drug_dim, drug_units, dropout)
        self.cell_net, cell_latent_dim = make_mlp(cell_dim, cell_units, dropout)
        if drug_latent_dim != cell_latent_dim:
            raise ValueError("Drug and cell branches must end at the same latent dimension.")

        latent_dim = drug_latent_dim
        self.latent_dim = latent_dim
        self.gate = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.Sigmoid())
        self.head = make_head(latent_dim * 2, head_units, dropout)

    def forward(self, drug_embedding: torch.Tensor, cell_embedding: torch.Tensor) -> torch.Tensor:
        drug_feat = self.drug_net(drug_embedding)
        cell_feat = self.cell_net(cell_embedding)

        combined = torch.cat([drug_feat, cell_feat], dim=-1)
        gate = self.gate(combined)

        fused_drug = gate * drug_feat
        fused_cell = (1.0 - gate) * cell_feat

        return self.head(torch.cat([fused_drug, fused_cell], dim=-1)).squeeze(-1)
