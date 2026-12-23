import argparse
import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from agent.baselines import MlpScoringNet
from agent.mappo import MappoTrainer, Transition
from agent.policy import CentralisedCritic
from agent.train import build_graph_inputs, evaluate_policy, get_reward_weights
from pysim.uav_env import UavRoutingEnv


def export_ts(model: torch.nn.Module, out_path: str, node_dim: int = 12, edge_dim: int = 5):
    model.eval()
    n_nodes = 12
    node_x = torch.randn(n_nodes, node_dim, dtype=torch.float32)
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 0, 0, 2]], dtype=torch.long)
    edge_attr = torch.rand(edge_index.shape[1], edge_dim, dtype=torch.float32)
    n_cand = n_nodes - 1
    cand_src = torch.zeros(n_cand, dtype=torch.long)
    cand_dst = torch.arange(1, n_nodes, dtype=torch.long)
    cand_edge_feat = torch.rand(n_cand, edge_dim, dtype=torch.float32)
    cand_mask = torch.ones(n_cand, dtype=torch.bool)
    cand_mask[2:] = False
    example = (node_x, edge_index, edge_attr, cand_src, cand_dst, cand_edge_feat, cand_mask)
    with torch.no_grad():
        ref = model(*example)
        traced = torch.jit.trace(model, example, check_trace=False)
        traced.eval()
        out = traced(*example)
    diff = float((ref - out).abs().max().item())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    traced.save(out_path)
    print(f"[EXPORTED] {out_path} (max_diff={diff:.2e})", flush=True)


def make_envs(cfg):
    tr_cfg = cfg["training"]
    speeds = [0.0, 5.0, 10.0, 20.0, 30.0]
    envs = {}
    for spd in speeds:
        e = UavRoutingEnv(
            config_path=cfg["scenario_config"],
            scenario=cfg["scenario"],
            n_uavs=int(cfg["n_uavs"]),
            speed=spd,
            trace_dir=cfg["trace_dir"],
            dt=float(tr_cfg["dt"]),
        )
        e.duration = float(tr_cfg["episode_duration_s"])
        envs[spd] = e
    return speeds, envs


def train_mappo_mlp(cfg, episodes: int, seed: int):
    print(f"\n=== Training MAPPO-MLP ({episodes} episodes) ===", flush=True)
    tr_cfg = cfg["training"]
    min_lt = float(tr_cfg["min_link_lifetime_s"])
    rollout_limit = int(tr_cfg["rollout_steps"])
    speeds, envs = make_envs(cfg)

    actor = MlpScoringNet(12, 5, 64)
    critic = CentralisedCritic(12, 64)
    trainer = MappoTrainer(
        actor=actor, critic=critic, lr=1.5e-4, gamma=0.99, gae_lambda=0.95,
        clip_eps=0.2, entropy_coef=0.02, value_coef=0.5, epochs=6, batch_size=256, device="cpu",
    )

    best_eval = -1.0
    ckpt_path = "agent/checkpoints/mappo_mlp.pt"
    ts_path = "agent/checkpoints/mappo_mlp_actor_ts.pt"

    for ep in range(1, episodes + 1):
        spd = speeds[(ep - 1) % len(speeds)]
        train_seed = seed + (((ep - 1) // len(speeds)) % 5)
        env = envs[spd]
        env.reset(seed=train_seed)
        buffer = []
        ep_reward = 0.0
        done = False

        while not done:
            pending = []

            def choose_fn(e, u, pkt):
                nx, ei, ea, cs, cd, cef, cm = build_graph_inputs(e, u, pkt, min_lt, 12)
                if not bool(cm.any().item()):
                    return None
                with torch.no_grad():
                    logits = actor(nx, ei, ea, cs, cd, cef, cm)
                    dist = torch.distributions.Categorical(logits=logits)
                    act_idx = int(dist.sample().item())
                    logp = float(dist.log_prob(torch.tensor(act_idx)).item())
                    val = float(critic(nx).item())
                nxt = int(cd[act_idx].item())
                ef_row = cef[act_idx]
                wd, wl, wq, wp = get_reward_weights(cfg, pkt.traffic_class, False)
                shaping = 0.2 * (wd * (-0.05) + wl * float(ef_row[0]) + wq * float(1.0 - ef_row[2]) + wp * (float(ef_row[3]) - 0.5))
                r_end = 1.0 if (nxt >= e.n_uavs and e.now <= pkt.deadline) else 0.0
                rew = shaping + r_end
                if len(buffer) < rollout_limit:
                    pending.append((nxt >= e.n_uavs, Transition(nx, ei, ea, cs, cd, cef, cm, act_idx, logp, rew, val, False)))
                return nxt

            prev_drop = env.stats["dropped"] + env.stats["expired"]
            done, stats = env.step_routing(choose_fn)
            new_losses = (stats["dropped"] + stats["expired"]) - prev_drop
            assigned = 0
            for delivered, tr in pending:
                if (not delivered) and assigned < new_losses:
                    tr.reward = -1.0
                    assigned += 1
                ep_reward += tr.reward
                buffer.append(tr)
            if done and buffer:
                buffer[-1].done = True

        metrics = trainer.update(buffer)
        if ep == 1 or ep % 20 == 0 or ep == episodes:
            e0, _ = evaluate_policy(envs[0.0], actor, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e5, _ = evaluate_policy(envs[5.0], actor, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e20, _ = evaluate_policy(envs[20.0], actor, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e30, _ = evaluate_policy(envs[30.0], actor, min_lt, "cpu", seed=seed, node_feat_dim=12)
            mean_e = (e0 + e5 + e20 + e30) / 4.0
            if mean_e >= best_eval:
                best_eval = mean_e
                torch.save({"actor": actor.state_dict(), "config": cfg}, ckpt_path)
            print(f"[MAPPO-MLP EP {ep:3d}/{episodes}] ent={metrics['entropy']:.3f} | 0={e0*100:4.1f}% 5={e5*100:4.1f}% 20={e20*100:4.1f}% 30={e30*100:4.1f}% (mean={mean_e*100:4.1f}%)", flush=True)

    actor.load_state_dict(torch.load(ckpt_path, map_location="cpu")["actor"])
    export_ts(actor, ts_path)


def train_dqn(cfg, episodes: int, seed: int):
    print(f"\n=== Training DQN-MLP ({episodes} episodes) ===", flush=True)
    tr_cfg = cfg["training"]
    min_lt = float(tr_cfg["min_link_lifetime_s"])
    speeds, envs = make_envs(cfg)

    q_net = MlpScoringNet(12, 5, 64)
    target_net = MlpScoringNet(12, 5, 64)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=3e-4)
    replay = deque(maxlen=12000)

    best_eval = -1.0
    ckpt_path = "agent/checkpoints/dqn.pt"
    ts_path = "agent/checkpoints/dqn_actor_ts.pt"

    for ep in range(1, episodes + 1):
        spd = speeds[(ep - 1) % len(speeds)]
        train_seed = seed + (((ep - 1) // len(speeds)) % 5)
        env = envs[spd]
        env.reset(seed=train_seed)
        eps = max(0.05, 0.30 - 0.25 * (ep / max(1, episodes)))
        done = False
        ep_items = []

        while not done:
            pending = []

            def choose_fn(e, u, pkt):
                nx, ei, ea, cs, cd, cef, cm = build_graph_inputs(e, u, pkt, min_lt, 12)
                if not bool(cm.any().item()):
                    return None
                valid_idx = torch.nonzero(cm, as_tuple=False).squeeze(-1)
                if random.random() < eps:
                    act_idx = int(valid_idx[random.randrange(len(valid_idx))].item())
                else:
                    with torch.no_grad():
                        q_vals = q_net(nx, ei, ea, cs, cd, cef, cm)
                        act_idx = int(torch.argmax(q_vals).item())
                nxt = int(cd[act_idx].item())
                ef_row = cef[act_idx]
                wd, wl, wq, wp = get_reward_weights(cfg, pkt.traffic_class, False)
                shaping = 0.2 * (wd * (-0.05) + wl * float(ef_row[0]) + wq * float(1.0 - ef_row[2]) + wp * (float(ef_row[3]) - 0.5))
                delivered = (nxt >= e.n_uavs and e.now <= pkt.deadline)
                rew = shaping + (1.0 if delivered else 0.0)
                if len(ep_items) < 1500:
                    pending.append([delivered, nx, ei, ea, cs, cd, cef, cm, act_idx, rew])
                return nxt

            prev_drop = env.stats["dropped"] + env.stats["expired"]
            done, stats = env.step_routing(choose_fn)
            new_losses = (stats["dropped"] + stats["expired"]) - prev_drop
            assigned = 0
            for item in pending:
                if (not item[0]) and assigned < new_losses:
                    item[9] = -1.0
                    assigned += 1
                ep_items.append(item)

        for item in ep_items:
            replay.append(tuple(item[1:]))

        # 60 gradient steps per episode
        if len(replay) >= 128:
            for _ in range(60):
                batch = random.sample(replay, 64)
                preds, targets = [], []
                for nx, ei, ea, cs, cd, cef, cm, act_idx, rew in batch:
                    q_all = q_net(nx, ei, ea, cs, cd, cef, cm)
                    preds.append(q_all[act_idx])
                    targets.append(torch.tensor(rew, dtype=torch.float32))
                loss = F.smooth_l1_loss(torch.stack(preds), torch.stack(targets))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
                opt.step()

        if ep % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())

        if ep == 1 or ep % 20 == 0 or ep == episodes:
            e0, _ = evaluate_policy(envs[0.0], q_net, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e5, _ = evaluate_policy(envs[5.0], q_net, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e20, _ = evaluate_policy(envs[20.0], q_net, min_lt, "cpu", seed=seed, node_feat_dim=12)
            e30, _ = evaluate_policy(envs[30.0], q_net, min_lt, "cpu", seed=seed, node_feat_dim=12)
            mean_e = (e0 + e5 + e20 + e30) / 4.0
            if mean_e >= best_eval:
                best_eval = mean_e
                torch.save({"actor": q_net.state_dict(), "config": cfg}, ckpt_path)
            print(f"[DQN-MLP   EP {ep:3d}/{episodes}] eps={eps:.2f} | 0={e0*100:4.1f}% 5={e5*100:4.1f}% 20={e20*100:4.1f}% 30={e30*100:4.1f}% (mean={mean_e*100:4.1f}%)", flush=True)

    q_net.load_state_dict(torch.load(ckpt_path, map_location="cpu")["actor"])
    export_ts(q_net, ts_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    with open("agent/configs/single_class.yaml") as f:
        cfg = yaml.safe_load(f)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_mappo_mlp(cfg, args.episodes, args.seed)
    train_dqn(cfg, args.episodes, args.seed)
