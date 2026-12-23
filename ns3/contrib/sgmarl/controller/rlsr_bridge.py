#!/usr/bin/env python3
"""Exact RLSR-Routing controller (Wumian et al., IEEE TMLCN 2026, Algorithm 1).
Modified tabular SARSA with aggregate action selection, loop-free path exploration,
and dual Local/Global Q-tables with knowledge reuse across sequential demands.
"""
import json
import math
import sys

# Table 5 hyperparameters
ALPHA = 0.9
GAMMA = 0.9
EPSILON = 0.0
TTL = 32
EPISODES = 75

# Table 4 QoS weights (balanced across latency, reliability, and load balancing)
W_C = 1.0  # Hop count
W_T = 1.0  # Transmission / processing rate
W_R = 1.0  # Link reliability
W_I = 1.0  # Traffic intensity
W_U = 1.0  # Link utilization

L_CONST = W_C + W_T + W_R + W_I + W_U + 0.1  # Eq. (2)
G_CONST = W_R + W_I + W_U                    # Eq. (3)

MAX_LINK_BW = 26.0    # Mb/s (802.11n nominal rate from scenario.yaml)
NODE_PROC_RATE = 50.0 # Mb/s
DEMAND_BW = 0.5       # Mb/s per flow demand
R_TRANS = (2.0 / math.pi) * math.atan(NODE_PROC_RATE)


def find_temp_path(src, dst, adj, q_table, ttl=TTL):
    """Aggregate action selection (Section VII-B): builds one acyclic path upfront."""
    path = [src]
    visited = {src}
    curr = src
    for _ in range(ttl):
        if curr == dst:
            break
        candidates = [v for v in adj.get(curr, ()) if v not in visited]
        if not candidates:
            break
        nxt = max(candidates, key=lambda v: q_table[curr][v])
        path.append(nxt)
        visited.add(nxt)
        curr = nxt
    return path


def sarsa_update(q_table, path, rewards, alpha=ALPHA, gamma=GAMMA):
    """Sequential single-step on-policy SARSA update along the executed path (Eq. 6)."""
    n_actions = len(rewards)
    for t in range(n_actions):
        u, v = path[t], path[t + 1]
        if t + 1 < n_actions:
            u_next, v_next = path[t + 1], path[t + 2]
            q_next = q_table[u_next][v_next]
        else:
            q_next = 0.0
        q_table[u][v] = (1.0 - alpha) * q_table[u][v] + alpha * (rewards[t] + gamma * q_next)


def rl_find_route(src, dst, adj, rel_map, link_used, node_in, global_q, use_global=True):
    """Algorithm 1: RL_FINDROUTE for one traffic demand."""
    if use_global:
        local_q = {u: dict(nbrs) for u, nbrs in global_q.items()}
    else:
        local_q = {u: {v: 0.0 for v in nbrs} for u, nbrs in adj.items()}

    for _ in range(EPISODES):
        temp_path = find_temp_path(src, dst, adj, local_q, TTL)
        if len(temp_path) < 2:
            break

        reached = (temp_path[-1] == dst)
        l_rewards = []
        g_rewards = []
        n_hops = len(temp_path) - 1

        for hop_idx in range(n_hops):
            u, v = temp_path[hop_idx], temp_path[hop_idx + 1]
            r_hop = 1.0 / (hop_idx + 1)
            r_rel = rel_map[(u, v)]

            cur_in = node_in.get(v, 0.0)
            est_in = cur_in + DEMAND_BW
            r_inten = max(0.0, 1.0 - cur_in / NODE_PROC_RATE)
            r_inten_est = max(0.0, 1.0 - est_in / NODE_PROC_RATE)

            cur_bw = link_used.get((u, v), 0.0)
            est_bw = cur_bw + DEMAND_BW
            r_util = max(0.0, 1.0 - cur_bw / MAX_LINK_BW)
            r_util_est = max(0.0, 1.0 - est_bw / MAX_LINK_BW)

            # Eq. (4) & Eq. (5)
            r_loc = (W_C * r_hop + W_T * R_TRANS + W_R * r_rel +
                     W_I * r_inten_est + W_U * r_util_est - L_CONST)
            r_glob = W_R * r_rel + W_I * r_inten + W_U * r_util - G_CONST

            # Last-action failure penalty (Section VII-D)
            if hop_idx == n_hops - 1 and not reached:
                r_loc = -L_CONST
                r_glob = -G_CONST

            l_rewards.append(r_loc)
            g_rewards.append(r_glob)

        sarsa_update(local_q, temp_path, l_rewards)
        sarsa_update(global_q, temp_path, g_rewards)

    final_path = find_temp_path(src, dst, adj, local_q, TTL)
    return final_path if (len(final_path) >= 2 and final_path[-1] == dst) else []


def main():
    data = json.load(sys.stdin)
    adj = {}
    rel_map = {}

    for edge in data.get("edges", []):
        u, v = int(edge["u"]), int(edge["v"])
        # Derive link reliability from normalized distance (cost = 1.0 + d / radio_range)
        norm_d = max(0.0, min(1.0, float(edge.get("cost", 1.5)) - 1.0))
        rel = max(0.05, 1.0 - 0.8 * (norm_d ** 2))
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
        rel_map[(u, v)] = rel
        rel_map[(v, u)] = rel

    # Persistent Global Q-table reused across sequential traffic demands
    global_q = {u: {v: 0.0 for v in nbrs} for u, nbrs in adj.items()}
    link_used = {}
    node_in = {}
    routes = {}

    for flow in data.get("flows", []):
        src, dst = int(flow["src"]), int(flow["dst"])
        if src not in adj or dst not in adj:
            routes[f"{src}->{dst}"] = []
            continue
        path = rl_find_route(src, dst, adj, rel_map, link_used, node_in, global_q, use_global=True)
        routes[f"{src}->{dst}"] = path
        for a, b in zip(path[:-1], path[1:]):
            link_used[(a, b)] = link_used.get((a, b), 0.0) + DEMAND_BW
            node_in[b] = node_in.get(b, 0.0) + DEMAND_BW

    json.dump({"routes": routes}, sys.stdout)


if __name__ == "__main__":
    main()
