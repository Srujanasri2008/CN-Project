import torch
import torch.nn as nn


class MlpScoringNet(nn.Module):
    """Per-node MLP encoder + edge scoring head (no GNN message passing).
    Matches SgMarlActor's exact 7-tensor TorchScript forward signature.
    """

    def __init__(self, node_feat_dim: int = 12, edge_feat_dim: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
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
        h = self.node_mlp(node_x)
        pair = torch.cat([h[cand_src], h[cand_dst], cand_edge_feat], dim=-1)
        scores = self.score_head(pair).squeeze(-1)
        return scores.masked_fill(~cand_mask, -1e9)
