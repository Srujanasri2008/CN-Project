import argparse
import csv
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ALL_METHODS = [
    "olsr",
    "aodv",
    "rlsr",
    "qlearning",
    "dqn",
    "mappo_mlp",
    "sgmarl_nobackup",
    "sgmarl_noclass",
    "sgmarl",
]

MODEL_MAP = {
    "dqn": "agent/checkpoints/dqn_actor_ts.pt",
    "mappo_mlp": "agent/checkpoints/mappo_mlp_actor_ts.pt",
    "sgmarl_nobackup": "agent/checkpoints/sgmarl_multi_actor.pt",
    "sgmarl_noclass": "agent/checkpoints/sgmarl_actor_ts.pt",
    "sgmarl": "agent/checkpoints/sgmarl_multi_actor.pt",
}


def find_uav_bin(ns3_dir: str) -> str:
    matches = glob.glob(os.path.join(ns3_dir, "build/scratch/uav/*uav_scenario*"))
    matches = [m for m in matches if os.access(m, os.X_OK) and not m.endswith(".o")]
    if not matches:
        raise FileNotFoundError(f"uav_scenario binary not found in {ns3_dir}/build/scratch/uav/")
    return matches[0]


def load_completed(csv_path: Path):
    done = set()
    if not csv_path.exists():
        return done
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                key = (
                    row["method"],
                    int(row["uavs"]),
                    int(float(row["speed_mps"])),
                    row["scenario"],
                    int(row["seed"]),
                )
                done.add(key)
            except (KeyError, ValueError):
                continue
    return done


def run_one(job, uav_bin, root_dir, env_vars, tmp_dir, timeout_s):
    method, uavs, speed, scenario, seed = job
    tag = f"{method}_u{uavs}_s{speed}_{scenario}_seed{seed}"
    tmp_csv = tmp_dir / f"{tag}.csv"
    if tmp_csv.exists():
        tmp_csv.unlink()

    cmd = [
        uav_bin,
        f"--config={root_dir}/scenario/scenario.yaml",
        f"--protocol={method}",
        f"--uavs={uavs}",
        f"--speed={speed}",
        f"--scenario={scenario}",
        f"--seed={seed}",
        "--export_trace=0",
        f"--trace_dir={root_dir}/traces",
        f"--output_csv={tmp_csv}",
    ]
    if method in MODEL_MAP:
        cmd.append(f"--model_path={root_dir}/{MODEL_MAP[method]}")

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, env=env_vars, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=timeout_s
        )
        elapsed = time.time() - t0
        if proc.returncode != 0 or not tmp_csv.exists():
            return job, False, elapsed, f"rc={proc.returncode} err={proc.stderr[-200:]}"
        lines = [ln.strip() for ln in tmp_csv.read_text().splitlines() if ln.strip()]
        tmp_csv.unlink(missing_ok=True)
        if len(lines) < 2:
            return job, False, elapsed, "empty csv"
        return job, True, elapsed, (lines[0], lines[1])
    except subprocess.TimeoutExpired:
        tmp_csv.unlink(missing_ok=True)
        return job, False, time.time() - t0, f"TIMEOUT ({timeout_s}s)"


def build_jobs(suite: str, seeds: int, methods):
    jobs = []
    if suite == "speed":
        for sc in ["A", "B"]:
            for spd in [5, 10, 20, 30]:
                for sd in range(1, seeds + 1):
                    for m in methods:
                        jobs.append((m, 10, spd, sc, sd))
    elif suite == "scale":
        for uavs in [20, 30]:
            for sd in range(1, seeds + 1):
                for m in methods:
                    jobs.append((m, uavs, 10, "A", sd))
    elif suite == "scale50":
        for sd in range(1, seeds + 1):
            for m in methods:
                jobs.append((m, 50, 10, "A", sd))
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["speed", "scale", "scale50"], required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root_dir = os.environ.get("SG_MARL_ROOT", str(Path.cwd()))
    ns3_dir = os.environ["NS3_DIR"]
    libtorch_dir = os.environ["LIBTORCH_DIR"]
    uav_bin = find_uav_bin(ns3_dir)

    out_csv = Path(args.out or f"{root_dir}/results/raw/stage9_{args.suite}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(f"{root_dir}/results/raw/.tmp_sweep")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env_vars = os.environ.copy()
    ld_extra = f"{libtorch_dir}/lib:{ns3_dir}/build/lib"
    env_vars["LD_LIBRARY_PATH"] = f"{ld_extra}:{env_vars.get('LD_LIBRARY_PATH', '')}"

    all_jobs = build_jobs(args.suite, args.seeds, args.methods)
    done_set = load_completed(out_csv)
    todo = [j for j in all_jobs if j not in done_set]
    print(f"[SWEEP {args.suite}] total={len(all_jobs)} already_done={len(done_set)} remaining={len(todo)} workers={args.workers}", flush=True)
    if not todo:
        print("[DONE] All jobs already completed.")
        return

    # Run RLSR jobs serially if present (to avoid any shared temp-file collision), others in parallel
    rlsr_jobs = [j for j in todo if j[0] == "rlsr"]
    par_jobs = [j for j in todo if j[0] != "rlsr"]

    header_written = out_csv.exists() and out_csv.stat().st_size > 0
    completed = 0
    failed = 0
    t_start = time.time()

    def record(res):
        nonlocal header_written, completed, failed
        job, ok, elapsed, payload = res
        completed += 1
        if ok:
            hdr, row = payload
            with out_csv.open("a", newline="") as f:
                if not header_written:
                    f.write(hdr + "\n")
                    header_written = True
                f.write(row + "\n")
            rate = completed / max(1e-6, (time.time() - t_start) / 60.0)
            eta = (len(todo) - completed) / max(1e-6, rate)
            print(f"[{completed:3d}/{len(todo)}] OK   {job} ({elapsed:5.1f}s) | ETA ~{eta:4.1f} min", flush=True)
        else:
            failed += 1
            print(f"[{completed:3d}/{len(todo)}] FAIL {job} ({elapsed:5.1f}s) | {payload}", flush=True)

    if par_jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, j, uav_bin, root_dir, env_vars, tmp_dir, args.timeout) for j in par_jobs]
            for fut in as_completed(futs):
                record(fut.result())

    for j in rlsr_jobs:
        record(run_one(j, uav_bin, root_dir, env_vars, tmp_dir, args.timeout))

    print(f"\n[FINISHED] suite={args.suite} ok={completed - failed} failed={failed} -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
