from dataclasses import dataclass
from typing import List
import torch
import torch.nn as nn


@dataclass
class Transition:
    node_x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    cand_src: torch.Tensor
    cand_dst: torch.Tensor
    cand_edge_feat: torch.Tensor
    cand_mask: torch.Tensor
    action_idx: int
    log_prob: float
    reward: float
    value: float
    done: bool


class MappoTrainer:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs: int = 6,
        batch_size: int = 256,
        device: str = "cpu",
    ):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr
        )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device

    def compute_gae(self, buffer: List[Transition], next_value: float = 0.0):
        n = len(buffer)
        advantages = torch.zeros(n, dtype=torch.float32)
        returns = torch.zeros(n, dtype=torch.float32)
        gae = 0.0
        for t in reversed(range(n)):
            tr = buffer[t]
            nv = next_value if t == n - 1 else buffer[t + 1].value
            mask = 0.0 if tr.done else 1.0
            delta = tr.reward + self.gamma * nv * mask - tr.value
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            returns[t] = gae + tr.value
        return advantages, returns

    def update(self, buffer: List[Transition], next_value: float = 0.0):
        if len(buffer) < 16:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = self.compute_gae(buffer, next_value)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        indices = torch.randperm(len(buffer))
        pol_losses, val_losses, entropies = [], [], []

        for _ in range(self.epochs):
            for start in range(0, len(buffer), self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                batch_pol_loss = 0.0
                batch_val_loss = 0.0
                batch_ent = 0.0

                for i in batch_idx.tolist():
                    tr = buffer[i]
                    node_x = tr.node_x.to(self.device)
                    edge_index = tr.edge_index.to(self.device)
                    edge_attr = tr.edge_attr.to(self.device)
                    cand_src = tr.cand_src.to(self.device)
                    cand_dst = tr.cand_dst.to(self.device)
                    cand_edge_feat = tr.cand_edge_feat.to(self.device)
                    cand_mask = tr.cand_mask.to(self.device)

                    logits = self.actor(node_x, edge_index, edge_attr, cand_src, cand_dst, cand_edge_feat, cand_mask)
                    dist = torch.distributions.Categorical(logits=logits)
                    act = torch.tensor(tr.action_idx, device=self.device)
                    new_logp = dist.log_prob(act)
                    ratio = torch.exp(new_logp - tr.log_prob)

                    adv = advantages[i].to(self.device)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                    pol_loss = -torch.min(surr1, surr2) - self.entropy_coef * dist.entropy()

                    val_pred = self.critic(node_x)
                    val_loss = self.value_coef * (val_pred - returns[i].to(self.device)).pow(2)

                    batch_pol_loss = batch_pol_loss + pol_loss
                    batch_val_loss = batch_val_loss + val_loss
                    batch_ent = batch_ent + dist.entropy()

                denom = float(len(batch_idx))
                loss = (batch_pol_loss + batch_val_loss) / denom
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
                self.optimizer.step()

                pol_losses.append(float((batch_pol_loss / denom).item()))
                val_losses.append(float((batch_val_loss / denom).item()))
                entropies.append(float((batch_ent / denom).item()))

        return {
            "policy_loss": sum(pol_losses) / max(1, len(pol_losses)),
            "value_loss": sum(val_losses) / max(1, len(val_losses)),
            "entropy": sum(entropies) / max(1, len(entropies)),
        }
