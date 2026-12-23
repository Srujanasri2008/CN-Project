import os
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yaml
from pysim.traffic import Packet, TrafficGenerator


def compute_link_lifetime(p_i: np.ndarray, v_i: np.ndarray, p_j: np.ndarray, v_j: np.ndarray, R: float, cap: float = 30.0) -> float:
    """Analytical link lifetime T_ij from relative position d and relative velocity v."""
    d = p_j - p_i
    v = v_j - v_i
    d2 = float(np.dot(d, d))
    if d2 >= R * R:
        return 0.0
    v2 = float(np.dot(v, v))
    if v2 < 1e-8:
        return cap
    dv = float(np.dot(d, v))
    disc = dv * dv - v2 * (d2 - R * R)
    if disc <= 0.0:
        return 0.0
    t = (-dv + np.sqrt(disc)) / v2
    return float(np.clip(t, 0.0, cap))


class UavRoutingEnv:
    """Fast 10 ms-step UAV network routing simulator driven by NS-3 traces."""

    def __init__(self, config_path: str = "scenario/scenario.yaml", scenario: str = "A",
                 n_uavs: int = 10, speed: float = 10.0, trace_dir: str = "traces",
                 max_queue: int = 50, dt: float = 0.01):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)
        self.scenario = scenario
        self.n_uavs = n_uavs
        self.n_gateways = int(self.cfg["nodes"]["gateways"])
        self.n_nodes = self.n_uavs + self.n_gateways
        self.speed = speed
        self.trace_dir = trace_dir
        self.max_queue = max_queue
        self.dt = dt
        self.duration = float(self.cfg["simulation"]["duration_s"])
        self.area_side = float(self.cfg["area"]["base_width_m"]) * np.sqrt(
            self.n_uavs / float(self.cfg["area"]["base_uav_count"])
        )
        self._load_channel_table()
        self.pos = np.zeros((self.n_nodes, 3), dtype=np.float32)
        self.vel = np.zeros((self.n_nodes, 3), dtype=np.float32)
        self.trace_data: Optional[np.ndarray] = None
        self.trace_dt = float(self.cfg["simulation"]["trace_interval_s"])

    def _load_channel_table(self):
        path = os.path.join(self.trace_dir, "channel_table.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            self.ch_dist = df["distance_m"].values.astype(np.float32)
            self.ch_prob = df["success_rate"].values.astype(np.float32)
            nonzero = self.ch_dist[self.ch_prob > 0.05]
            self.radio_range = float(nonzero.max()) if len(nonzero) > 0 else 450.0
        else:
            self.ch_dist = np.arange(10, 460, 10, dtype=np.float32)
            self.ch_prob = np.clip(1.0 - (self.ch_dist / 450.0) ** 2, 0.0, 1.0)
            self.radio_range = 400.0

    def link_success_prob(self, dist: float) -> float:
        if dist >= self.radio_range:
            return 0.0
        return float(np.interp(dist, self.ch_dist, self.ch_prob))

    def _load_or_init_mobility(self, seed: int):
        trace_path = os.path.join(
            self.trace_dir, f"mobility_seed{seed}_uavs{self.n_uavs}_speed{int(self.speed)}.csv"
        )
        if os.path.exists(trace_path):
            df = pd.read_csv(trace_path)
            times = np.sort(df["time_s"].unique())
            arr = np.zeros((len(times), self.n_uavs, 6), dtype=np.float32)
            for idx, grp in df.groupby("node_id"):
                if int(idx) < self.n_uavs:
                    vals = grp.sort_values("time_s")[["x", "y", "z", "vx", "vy", "vz"]].values
                    m = min(len(times), len(vals))
                    arr[:m, int(idx), :] = vals[:m]
            self.trace_data = arr
        else:
            self.trace_data = None
            self.pos[:self.n_uavs, 0] = self.rng.uniform(100.0, self.area_side - 100.0, self.n_uavs)
            self.pos[:self.n_uavs, 1] = self.rng.uniform(100.0, self.area_side - 100.0, self.n_uavs)
            self.pos[:self.n_uavs, 2] = self.rng.uniform(50.0, 150.0, self.n_uavs)
            if self.speed > 0.01:
                ang = self.rng.uniform(0, 2 * np.pi, self.n_uavs)
                spd = self.rng.uniform(0.5 * self.speed, self.speed, self.n_uavs)
                self.vel[:self.n_uavs, 0] = spd * np.cos(ang)
                self.vel[:self.n_uavs, 1] = spd * np.sin(ang)
            else:
                self.vel[:self.n_uavs] = 0.0

        self.pos[self.n_uavs] = [50.0, self.area_side * 0.5, 15.0]
        if self.n_gateways > 1:
            self.pos[self.n_uavs + 1] = [self.area_side - 50.0, self.area_side * 0.5, 15.0]
        self.vel[self.n_uavs:] = 0.0

    def _update_positions(self):
        if self.trace_data is not None:
            idx_f = self.now / self.trace_dt
            i0 = min(int(idx_f), len(self.trace_data) - 1)
            i1 = min(i0 + 1, len(self.trace_data) - 1)
            alpha = idx_f - i0
            interp = (1.0 - alpha) * self.trace_data[i0] + alpha * self.trace_data[i1]
            self.pos[:self.n_uavs] = interp[:, :3]
            self.vel[:self.n_uavs] = interp[:, 3:6]
        elif self.speed > 0.01:
            self.pos[:self.n_uavs] += self.vel[:self.n_uavs] * self.dt
            for dim, lo, hi in [(0, 0.0, self.area_side), (1, 0.0, self.area_side), (2, 50.0, 150.0)]:
                hit_lo = self.pos[:self.n_uavs, dim] < lo
                hit_hi = self.pos[:self.n_uavs, dim] > hi
                self.vel[:self.n_uavs, dim] = np.where(hit_lo | hit_hi, -self.vel[:self.n_uavs, dim], self.vel[:self.n_uavs, dim])
                self.pos[:self.n_uavs, dim] = np.clip(self.pos[:self.n_uavs, dim], lo, hi)

    def reset(self, seed: int = 1) -> Dict:
        self.rng = np.random.default_rng(seed)
        self.now = 0.0
        self._load_or_init_mobility(seed)
        self._update_positions()
        self.queues: List[List[deque]] = [[deque() for _ in range(4)] for _ in range(self.n_nodes)]
        self.traffic = TrafficGenerator(self.cfg, self.scenario, self.n_uavs, self.n_uavs, self.rng)
        self.stats = {"tx": 0, "rx": 0, "dropped": 0, "expired": 0, "delay_sum": 0.0, "deadline_ok": 0}
        return self.get_state()

    def get_neighbors(self, node_id: int) -> List[Tuple[int, float, float, float]]:
        nbrs = []
        p_i, v_i = self.pos[node_id], self.vel[node_id]
        for j in range(self.n_nodes):
            if j == node_id:
                continue
            dist = float(np.linalg.norm(self.pos[j] - p_i))
            if dist < self.radio_range:
                prob = self.link_success_prob(dist)
                t_ij = compute_link_lifetime(p_i, v_i, self.pos[j], self.vel[j], self.radio_range)
                nbrs.append((j, dist, prob, t_ij))
        return nbrs

    def pop_highest_priority(self, node_id: int) -> Optional[Packet]:
        for c in range(4):
            if self.queues[node_id][c]:
                return self.queues[node_id][c].popleft()
        return None

    def get_state(self) -> Dict:
        return {"time": self.now, "pos": self.pos.copy(), "vel": self.vel.copy()}

    def shortest_path_next_hop(self, src: int, dst: int, visited: set) -> Optional[int]:
        q = deque([(src, None)])
        seen = set(visited) | {src}
        while q:
            u, first_hop = q.popleft()
            if u == dst:
                return first_hop
            for v, _, prob, _ in self.get_neighbors(u):
                if v not in seen and prob > 0.1:
                    seen.add(v)
                    q.append((v, v if first_hop is None else first_hop))
        return None

    def step_routing(self, choose_next_hop_fn) -> Tuple[bool, Dict]:
        self.now += self.dt
        self._update_positions()

        for pkt in self.traffic.generate(self.now, self.dt):
            self.stats["tx"] += 1
            if len(self.queues[pkt.src][pkt.traffic_class]) < self.max_queue:
                self.queues[pkt.src][pkt.traffic_class].append(pkt)
            else:
                self.stats["dropped"] += 1

        for u in range(self.n_uavs):
            pkt = self.pop_highest_priority(u)
            if pkt is None:
                continue
            if self.now > pkt.deadline or pkt.hops >= 16:
                self.stats["expired"] += 1
                continue
            nxt = choose_next_hop_fn(self, u, pkt)
            if nxt is None:
                self.stats["dropped"] += 1
                continue
            dist = float(np.linalg.norm(self.pos[nxt] - self.pos[u]))
            if self.rng.random() <= self.link_success_prob(dist):
                pkt.hops += 1
                pkt.curr_node = nxt
                pkt.visited.add(nxt)
                if nxt >= self.n_uavs:
                    self.stats["rx"] += 1
                    self.stats["delay_sum"] += (self.now - pkt.created_at)
                    if self.now <= pkt.deadline:
                        self.stats["deadline_ok"] += 1
                elif len(self.queues[nxt][pkt.traffic_class]) < self.max_queue:
                    self.queues[nxt][pkt.traffic_class].append(pkt)
                else:
                    self.stats["dropped"] += 1
            else:
                self.stats["dropped"] += 1

        done = self.now >= self.duration
        return done, self.stats
