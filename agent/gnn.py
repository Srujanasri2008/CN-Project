from typing import Optional
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class GatEncoder(nn.Module):
    """Two-layer GATv2 encoder over the local 1-hop UAV neighbour graph."""

    def __init__(self, in_dim: int = 12, edge_dim: int = 5, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gat1 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            concat=True,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gat2 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            concat=True,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.input_proj(x)
        h = self.input_proj(x)
        h = self.act(self.norm1(self.gat1(h, edge_index, edge_attr) + h))
        h = self.act(self.norm2(self.gat2(h, edge_index, edge_attr) + h))
        return h
