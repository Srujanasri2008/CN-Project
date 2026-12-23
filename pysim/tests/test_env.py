import time
import numpy as np
from pysim.uav_env import UavRoutingEnv, compute_link_lifetime


def test_link_lifetime_formula():
    p_i = np.array([0.0, 0.0, 100.0])
    v_i = np.array([0.0, 0.0, 0.0])
    p_j = np.array([100.0, 0.0, 100.0])
    v_j = np.array([10.0, 0.0, 0.0])
    t = compute_link_lifetime(p_i, v_i, p_j, v_j, R=300.0)
    assert abs(t - 20.0) < 1e-4


def test_static_shortest_path_and_speed():
    env = UavRoutingEnv(config_path="scenario/scenario.yaml", scenario="A", n_uavs=10, speed=0.0)
    env.duration = 60.0
    env.reset(seed=1)
    for i in range(env.n_uavs):
        env.pos[i] = [100.0 + i * 100.0, 750.0, 80.0]
        env.vel[i] = [0.0, 0.0, 0.0]

    t0 = time.perf_counter()
    done = False
    while not done:
        done, stats = env.step_routing(lambda e, u, p: e.shortest_path_next_hop(u, p.dst, p.visited))
    elapsed = time.perf_counter() - t0
    sim_sec_per_min = (env.duration / max(elapsed, 1e-6)) * 60.0
    pdr = stats["rx"] / max(1, stats["tx"])
    print(f"[PYSIM CHECK] PDR={pdr*100:.1f}% | Speed={sim_sec_per_min:.0f} sim-sec/min | Tx={stats['tx']} Rx={stats['rx']}")
    assert stats["tx"] > 0
    assert pdr > 0.85
    assert sim_sec_per_min >= 1000.0
