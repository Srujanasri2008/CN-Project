import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from agent.mappo import MappoTrainer, Transition
from agent.policy import CentralisedCritic, SgMarlActor
from pysim.uav_env import UavRoutingEnv


def get_reward_weights(cfg: dict, pkt_class: int, use_class_reward: bool):
    rw = cfg.get("reward_weights", {})
    if not use_class_reward:
        d = rw.get("default", {"delay": 0.35, "link": 0.30, "queue": 0.15, "progress": 0.20})
        return d["delay"], d["link"], d["queue"], d["progress"]
    key = f"class_{pkt_class}"
    if key in rw:
        c = rw[key]
        return c["delay"], c["link"], c["queue"], c["progress"]
    d = rw.get("default", {"delay": 0.35, "link": 0.30, "queue": 0.15, "progress": 0.20})
    return d["delay"], d["link"], d["queue"], d["progress"]


def build_graph_inputs(env: UavRoutingEnv, u: int, pkt, min_lifetime_s: float, node_feat_dim: int = 12):
    n = env.n_nodes
    scale = max(1.0, env.area_side)
    dst_pos = env.pos[pkt.dst] / scale
    time_left = float(np.clip((pkt.deadline - env.now) / 1.0, 0.0, 1.0))

    node_x = np.zeros((n, node_feat_dim), dtype=np.float32)
    for i in range(n):
        q_lens = [min(1.0, len(env.queues[i][c]) / max(1, env.max_queue)) for c in range(4)]
        spd = float(np.linalg.norm(env.vel[i])) / 35.0
        is_gw = 1.0 if i >= env.n_uavs else 0.0
        node_x[i, :3] = env.pos[i] / scale
        node_x[i, 3] = min(1.0, spd)
        node_x[i, 4:8] = q_lens
        node_x[i, 8:11] = dst_pos
        node_x[i, 11] = max(time_left, is_gw)
        if node_feat_dim >= 16:
            cls_idx = min(3, max(0, int(pkt.traffic_class)))
            node_x[i, 12 + cls_idx] = 1.0

    edges_u, edges_v, edges_attr = [], [], []
    nbrs = env.get_neighbors(u)
    nbr_map = {j: (dist, prob, t_ij) for j, dist, prob, t_ij in nbrs}

    for i in range(n):
        for j, dist, prob, t_ij in env.get_neighbors(i):
            edges_u.append(i)
            edges_v.append(j)
            q_j = min(1.0, len(env.queues[j][pkt.traffic_class]) / max(1, env.max_queue))
            prog = float(np.clip((np.linalg.norm(env.pos[i] - env.pos[pkt.dst]) - np.linalg.norm(env.pos[j] - env.pos[pkt.dst])) / scale + 0.5, 0.0, 1.0))
            is_dst = 1.0 if j == pkt.dst or j >= env.n_uavs else 0.0
            edges_attr.append([prob, min(1.0, t_ij / 30.0), q_j, prog, is_dst])

    if not edges_u:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 5), dtype=torch.float32)
    else:
        edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long)
        edge_attr = torch.tensor(edges_attr, dtype=torch.float32)

    cand_src, cand_dst, cand_ef, cand_mask = [], [], [], []
    d_u_dst = float(np.linalg.norm(env.pos[u] - env.pos[pkt.dst]))
    for j in range(n):
        if j == u:
            continue
        in_nbr = j in nbr_map
        dist, prob, t_ij = nbr_map.get(j, (scale, 0.0, 0.0))
        q_j = min(1.0, len(env.queues[j][pkt.traffic_class]) / max(1, env.max_queue))
        prog = float(np.clip((d_u_dst - float(np.linalg.norm(env.pos[j] - env.pos[pkt.dst]))) / scale + 0.5, 0.0, 1.0))
        is_dst = 1.0 if j == pkt.dst or j >= env.n_uavs else 0.0
        valid = in_nbr and (t_ij >= min_lifetime_s or j >= env.n_uavs) and (j not in pkt.visited)
        cand_src.append(u)
        cand_dst.append(j)
        cand_ef.append([prob, min(1.0, t_ij / 30.0), q_j, prog, is_dst])
        cand_mask.append(valid)

    return (
        torch.tensor(node_x, dtype=torch.float32),
        edge_index,
        edge_attr,
        torch.tensor(cand_src, dtype=torch.long),
        torch.tensor(cand_dst, dtype=torch.long),
        torch.tensor(cand_ef, dtype=torch.float32),
        torch.tensor(cand_mask, dtype=torch.bool),
    )


def evaluate_policy(env: UavRoutingEnv, actor: SgMarlActor, min_lt: float, device: str, seed: int = 1, node_feat_dim: int = 12):
    actor.eval()
    env.reset(seed=seed)
    done = False
    while not done:
        def greedy_fn(e, u, pkt):
            node_x, ei, ea, cs, cd, cef, cm = build_graph_inputs(e, u, pkt, min_lt, node_feat_dim)
            if not bool(cm.any().item()):
                return None
            with torch.no_grad():
                logits = actor(node_x.to(device), ei.to(device), ea.to(device),
                               cs.to(device), cd.to(device), cef.to(device), cm.to(device))
                act_idx = int(torch.argmax(logits).item())
            return int(cd[act_idx].item())
        done, stats = env.step_routing(greedy_fn)
    actor.train()
    pdr = stats["rx"] / max(1, stats["tx"])
    delay_ms = (stats["delay_sum"] / max(1, stats["rx"])) * 1000.0
    return pdr, delay_ms


def save_learning_curves(history: list, csv_path: str, fig_path: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "speed", "reward", "pdr", "delay_ms", "entropy"])
        w.writeheader()
        w.writerows(history)

    eps = [r["episode"] for r in history]
    rews = [r["reward"] for r in history]
    pdrs = [r["pdr"] * 100.0 for r in history]
    ents = [r["entropy"] for r in history]

    def smooth(arr, k=10):
        if len(arr) < k:
            return arr
        return np.convolve(arr, np.ones(k) / k, mode="same")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(eps, rews, alpha=0.3)
    axes[0].plot(eps, smooth(rews), linewidth=2)
    axes[0].set_title("Episode Reward")
    axes[0].set_xlabel("Episode")

    axes[1].plot(eps, pdrs, alpha=0.3)
    axes[1].plot(eps, smooth(pdrs), linewidth=2)
    axes[1].set_title("Training PDR (%)")
    axes[1].set_xlabel("Episode")

    axes[2].plot(eps, ents, linewidth=2, color="tab:orange")
    axes[2].set_title("Policy Entropy")
    axes[2].set_xlabel("Episode")

    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="agent/configs/single_class.yaml")
    parser.add_argument("--no-class-reward", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    tr_cfg = cfg["training"]
    m_cfg = cfg["model"]
    node_feat_dim = int(m_cfg.get("node_feat_dim", 12))
    episodes = args.episodes or int(tr_cfg["episodes"])
    use_class_reward = not args.no_class_reward

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_speeds = [0.0, 5.0, 10.0, 20.0, 30.0]
    envs = {}
    for spd in train_speeds:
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

    actor = SgMarlActor(
        node_feat_dim=m_cfg["node_feat_dim"],
        edge_feat_dim=m_cfg["edge_feat_dim"],
        hidden_dim=m_cfg["hidden_dim"],
        heads=m_cfg["heads"],
        dropout=m_cfg["dropout"],
    )
    critic = CentralisedCritic(node_feat_dim=m_cfg["node_feat_dim"], hidden_dim=m_cfg["hidden_dim"])
    trainer = MappoTrainer(
        actor=actor,
        critic=critic,
        lr=min(float(tr_cfg["lr"]), 1.5e-4),
        gamma=float(tr_cfg["gamma"]),
        gae_lambda=float(tr_cfg["gae_lambda"]),
        clip_eps=float(tr_cfg["clip_eps"]),
        entropy_coef=max(float(tr_cfg["entropy_coef"]), 0.02),
        value_coef=float(tr_cfg["value_coef"]),
        epochs=int(tr_cfg["epochs"]),
        batch_size=int(tr_cfg["batch_size"]),
        device=device,
    )

    os.makedirs(os.path.dirname(tr_cfg["checkpoint_path"]), exist_ok=True)
    writer = SummaryWriter(log_dir=tr_cfg["log_dir"])
    min_lt = float(tr_cfg["min_link_lifetime_s"])
    rollout_limit = int(tr_cfg["rollout_steps"])
    best_eval_pdr = -1.0
    history = []

    for ep in range(1, episodes + 1):
        spd = train_speeds[(ep - 1) % len(train_speeds)]
        train_seed = args.seed + (((ep - 1) // len(train_speeds)) % 5)
        env = envs[spd]
        env.reset(seed=train_seed)
        buffer = []
        ep_reward = 0.0
        done = False

        while not done:
            pending = []

            def choose_fn(e, u, pkt):
                node_x, ei, ea, cs, cd, cef, cm = build_graph_inputs(e, u, pkt, min_lt, node_feat_dim)
                if not bool(cm.any().item()):
                    return None
                with torch.no_grad():
                    logits = actor(node_x.to(device), ei.to(device), ea.to(device),
                                   cs.to(device), cd.to(device), cef.to(device), cm.to(device))
                    dist = torch.distributions.Categorical(logits=logits)
                    act_idx = int(dist.sample().item())
                    logp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    val = float(critic(node_x.to(device)).item())
                nxt = int(cd[act_idx].item())
                ef_row = cef[act_idx]
                wd, wl, wq, wp = get_reward_weights(cfg, pkt.traffic_class, use_class_reward)
                r_link = float(ef_row[0].item())
                r_queue = float(1.0 - ef_row[2].item())
                r_prog = float(ef_row[3].item()) - 0.5
                r_delay = -0.05
                shaping = 0.2 * (wd * r_delay + wl * r_link + wq * r_queue + wp * r_prog)
                r_end = 1.0 if (nxt >= e.n_uavs and e.now <= pkt.deadline) else 0.0
                rew = shaping + r_end
                if len(buffer) < rollout_limit:
                    pending.append((nxt >= e.n_uavs, Transition(node_x, ei, ea, cs, cd, cef, cm, act_idx, logp, rew, val, False)))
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
        pdr = stats["rx"] / max(1, stats["tx"])
        avg_delay_ms = (stats["delay_sum"] / max(1, stats["rx"])) * 1000.0
        history.append({
            "episode": ep, "speed": spd, "reward": ep_reward,
            "pdr": pdr, "delay_ms": avg_delay_ms, "entropy": metrics["entropy"],
        })

        writer.add_scalar("reward/episode", ep_reward, ep)
        writer.add_scalar("metrics/pdr", pdr, ep)
        writer.add_scalar("metrics/avg_delay_ms", avg_delay_ms, ep)
        writer.add_scalar("loss/policy", metrics["policy_loss"], ep)
        writer.add_scalar("loss/value", metrics["value_loss"], ep)
        writer.add_scalar("policy/entropy", metrics["entropy"], ep)

        if ep == 1 or ep % 20 == 0 or ep == episodes:
            e0, _ = evaluate_policy(envs[0.0], actor, min_lt, device, seed=args.seed, node_feat_dim=node_feat_dim)
            e5, _ = evaluate_policy(envs[5.0], actor, min_lt, device, seed=args.seed, node_feat_dim=node_feat_dim)
            e20, _ = evaluate_policy(envs[20.0], actor, min_lt, device, seed=args.seed, node_feat_dim=node_feat_dim)
            e30, _ = evaluate_policy(envs[30.0], actor, min_lt, device, seed=args.seed, node_feat_dim=node_feat_dim)
            mean_eval = (e0 + e5 + e20 + e30) / 4.0
            writer.add_scalar("eval/mean_pdr", mean_eval, ep)
            if mean_eval >= best_eval_pdr:
                best_eval_pdr = mean_eval
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "config": cfg}, tr_cfg["checkpoint_path"])
            print(
                f"[EP {ep:3d}/{episodes}] spd={int(spd):2d} rew={ep_reward:6.1f} ent={metrics['entropy']:.3f} | "
                f"eval PDR: 0m/s={e0*100:4.1f}% 5m/s={e5*100:4.1f}% 20m/s={e20*100:4.1f}% 30m/s={e30*100:4.1f}% (mean={mean_eval*100:4.1f}%)"
            )

    writer.close()
    tag = "stage8_multi" if node_feat_dim >= 16 else "stage5"
    save_learning_curves(history, f"results/raw/{tag}_training_log.csv", f"results/figures/{tag}_learning_curve.png")
    print(f"[SAVED] Best checkpoint (mean_eval_PDR={best_eval_pdr*100:.1f}%) -> {tr_cfg['checkpoint_path']}")
    print("[SAVED] Learning curve -> results/figures/stage5_learning_curve.png")


if __name__ == "__main__":
    main()
