from typing import Tuple
import torch
import torch.nn as nn
from agent.gnn import GatEncoder


class SgMarlActor(nn.Module):
    """Shared GNN actor scoring candidate next hops with action masking & backup selection."""

    def __init__(self, node_feat_dim: int = 12, edge_feat_dim: int = 5, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.encoder = GatEncoder(node_feat_dim, edge_feat_dim, hidden_dim, heads, dropout)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        cand_src: torch.Tensor,
        cand_dst: torch.Tensor,
        cand_edge_feat: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns masked logits of shape [num_candidates]."""
        h = self.encoder(node_x, edge_index, edge_attr)
        pair = torch.cat([h[cand_src], h[cand_dst], cand_edge_feat], dim=-1)
        logits = self.score_head(pair).squeeze(-1)
        return logits.masked_fill(~cand_mask, -1e9)

    @staticmethod
    def select_primary_and_backup(probs: torch.Tensor, cand_dst: torch.Tensor, cand_mask: torch.Tensor) -> Tuple[int, int]:
        valid_indices = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            return -1, -1
        valid_probs = probs[valid_indices]
        order = torch.argsort(valid_probs, descending=True)
        primary = int(cand_dst[valid_indices[order[0]]].item())
        backup = int(cand_dst[valid_indices[order[1]]].item()) if order.numel() > 1 else primary
        return primary, backup


class CentralisedCritic(nn.Module):
    """CTDE critic on the SDN controller reading pooled global graph state."""

    def __init__(self, node_feat_dim: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(node_feat_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([node_x.mean(dim=0), node_x.max(dim=0).values], dim=-1)
        return self.net(pooled).squeeze(-1)
