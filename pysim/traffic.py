from dataclasses import dataclass, field
from typing import List, Set
import numpy as np


@dataclass
class Packet:
    pkt_id: int
    src: int
    dst: int
    traffic_class: int  # 0=alert, 1=voice/sensor, 2=video, 3=bulk
    size_bytes: int
    created_at: float
    deadline: float
    curr_node: int
    visited: Set[int] = field(default_factory=set)
    hops: int = 0


class TrafficGenerator:
    """Generates packets matching scenario/scenario.yaml profiles for Scenarios A and B."""

    def __init__(self, cfg: dict, scenario: str, n_uavs: int, dst_node: int, rng: np.random.Generator):
        self.cfg = cfg
        self.scenario = scenario
        self.n_uavs = n_uavs
        self.dst_node = dst_node
        self.rng = rng
        self.next_pkt_id = 0
        self.warmup = float(cfg["simulation"]["warmup_s"])

    def _make_pkt(self, src: int, tclass: int, size_b: int, now: float, deadline_ms: float) -> Packet:
        pid = self.next_pkt_id
        self.next_pkt_id += 1
        return Packet(
            pkt_id=pid,
            src=src,
            dst=self.dst_node,
            traffic_class=tclass,
            size_bytes=size_b,
            created_at=now,
            deadline=now + deadline_ms / 1000.0,
            curr_node=src,
            visited={src},
        )

    def generate(self, now: float, dt: float) -> List[Packet]:
        if now < self.warmup:
            return []
        pkts: List[Packet] = []
        if self.scenario == "A":
            sc = self.cfg["traffic"]["A"]
            p_alert = dt / float(sc["emergency_alert"]["interval_s"])
            for f in range(int(sc["emergency_alert"]["flows"])):
                if self.rng.random() < p_alert:
                    pkts.append(self._make_pkt(f % self.n_uavs, 0, int(sc["emergency_alert"]["packet_size_bytes"]), now, float(sc["emergency_alert"]["deadline_ms"])))
            p_voice = dt / float(sc["voice"]["interval_s"])
            for f in range(int(sc["voice"]["flows"])):
                if self.rng.random() < p_voice:
                    pkts.append(self._make_pkt((2 + f) % self.n_uavs, 1, int(sc["voice"]["packet_size_bytes"]), now, float(sc["voice"]["deadline_ms"])))
            vid_rate_pps = (float(sc["video"]["rate_kbps"]) * 1000.0) / (8.0 * float(sc["video"]["packet_size_bytes"]))
            if self.rng.random() < min(1.0, dt * vid_rate_pps * 0.1):
                pkts.append(self._make_pkt(4 % self.n_uavs, 2, int(sc["video"]["packet_size_bytes"]), now, float(sc["video"]["deadline_ms"])))
            bulk_rate_pps = (float(sc["background_bulk"]["rate_kbps"]) * 1000.0) / (8.0 * float(sc["background_bulk"]["packet_size_bytes"]))
            if self.rng.random() < min(1.0, dt * bulk_rate_pps * 0.1):
                pkts.append(self._make_pkt(5 % self.n_uavs, 3, int(sc["background_bulk"]["packet_size_bytes"]), now, float(sc["background_bulk"]["deadline_ms"])))
        else:
            sc = self.cfg["traffic"]["B"]
            p_dis = dt / float(sc["disease_alert"]["mean_interval_s"])
            for f in range(int(sc["disease_alert"]["flows"])):
                if self.rng.random() < p_dis:
                    pkts.append(self._make_pkt((1 + f * 4) % self.n_uavs, 0, int(sc["disease_alert"]["packet_size_bytes"]), now, float(sc["disease_alert"]["deadline_ms"])))
            p_soil = dt / float(sc["soil_temp_sensor"]["interval_s"])
            for u in range(self.n_uavs):
                if self.rng.random() < p_soil:
                    pkts.append(self._make_pkt(u, 1, int(sc["soil_temp_sensor"]["packet_size_bytes"]), now, float(sc["soil_temp_sensor"]["deadline_ms"])))
            p_img = dt / 2.0
            for f in range(int(sc["crop_image"]["flows"])):
                if self.rng.random() < p_img:
                    pkts.append(self._make_pkt((f * 3) % self.n_uavs, 3, int(sc["crop_image"]["packet_size_bytes"]), now, float(sc["crop_image"]["deadline_ms"])))
        return pkts
