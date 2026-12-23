from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
RAW = ROOT / "results/raw"
FIG_DIR = ROOT / "results/figures"
TAB_DIR = ROOT / "results/tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

LABELS = {
    "sgmarl": "SG-MARL (Full)",
    "sgmarl_noclass": "SG-MARL (No-Class)",
    "sgmarl_nobackup": "SG-MARL (No-Backup)",
    "mappo_mlp": "MAPPO-MLP",
    "dqn": "DQN-MLP",
    "qlearning": "Q-Learning",
    "rlsr": "RLSR (SDN)",
    "olsr": "OLSR",
    "aodv": "AODV",
}

STYLES = {
    "sgmarl":          {"color": "#d62728", "marker": "o", "ls": "-",  "lw": 2.4},
    "sgmarl_noclass":  {"color": "#ff7f0e", "marker": "s", "ls": "--", "lw": 2.0},
    "sgmarl_nobackup": {"color": "#e377c2", "marker": "^", "ls": ":",  "lw": 1.8},
    "mappo_mlp":       {"color": "#9467bd", "marker": "D", "ls": "-.", "lw": 1.8},
    "dqn":             {"color": "#8c564b", "marker": "v", "ls": "-.", "lw": 1.6},
    "qlearning":       {"color": "#17becf", "marker": "P", "ls": "--", "lw": 1.6},
    "rlsr":            {"color": "#1f77b4", "marker": "X", "ls": "-",  "lw": 1.8},
    "olsr":            {"color": "#2ca02c", "marker": "*", "ls": "-",  "lw": 1.8},
    "aodv":            {"color": "#7f7f7f", "marker": "x", "ls": ":",  "lw": 1.6},
}

METHOD_ORDER = [
    "sgmarl", "sgmarl_noclass", "sgmarl_nobackup",
    "mappo_mlp", "dqn", "qlearning", "rlsr", "olsr", "aodv"
]


def ci95(series: pd.Series) -> float:
    vals = series.dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 2:
        return 0.0
    sd = np.std(vals, ddof=1)
    if sd == 0:
        return 0.0
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return float(t_crit * sd / np.sqrt(n))


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {FIG_DIR / stem}.png & .pdf")


def build_summary_tables(df_all: pd.DataFrame):
    rows = []
    for (sc, uavs, spd, m), g in df_all.groupby(["scenario", "uavs", "speed_mps", "method"]):
        rows.append({
            "scenario": sc,
            "uavs": int(uavs),
            "speed_mps": int(spd),
            "method": m,
            "n_seeds": len(g),
            "pdr_mean_pct": g["pdr"].mean() * 100,
            "pdr_ci95_pct": ci95(g["pdr"] * 100),
            "delay_mean_ms": g["avg_delay_ms"].mean(),
            "delay_ci95_ms": ci95(g["avg_delay_ms"]),
            "dsr_mean_pct": g["deadline_success_rate"].mean() * 100,
            "dsr_ci95_pct": ci95(g["deadline_success_rate"] * 100),
            "tput_mean_kbps": g["throughput_kbps"].mean(),
            "ctrl_mean_mb": g["control_bytes"].mean() / 1e6,
            "ctrl_ci95_mb": ci95(g["control_bytes"] / 1e6),
            "recovery_mean_ms": g["recovery_time_ms"].mean(),
        })
    summary = pd.DataFrame(rows).sort_values(["scenario", "uavs", "speed_mps", "method"])
    summary.to_csv(TAB_DIR / "stage9_summary_ci.csv", index=False)
    print(f"[SAVED] {TAB_DIR / 'stage9_summary_ci.csv'} ({len(summary)} rows)")
    return summary


def run_wilcoxon_tests(df_speed: pd.DataFrame, df_scale_all: pd.DataFrame):
    records = []
    # 1. Paired across (speed, seed) on 10-UAV speed sweep (n=20 pairs per scenario)
    for sc in ["A", "B"]:
        sub = df_speed[df_speed["scenario"] == sc]
        for ref in ["sgmarl", "sgmarl_noclass"]:
            ref_df = sub[sub["method"] == ref].set_index(["speed_mps", "seed"])
            for base in METHOD_ORDER:
                if base == ref:
                    continue
                b_df = sub[sub["method"] == base].set_index(["speed_mps", "seed"])
                idx = ref_df.index.intersection(b_df.index)
                for metric, scale_f in [("pdr", 100.0), ("avg_delay_ms", 1.0), ("deadline_success_rate", 100.0)]:
                    a = ref_df.loc[idx, metric].to_numpy() * scale_f
                    b = b_df.loc[idx, metric].to_numpy() * scale_f
                    diff = a - b
                    if np.allclose(diff, 0):
                        stat, pval = 0.0, 1.0
                    else:
                        stat, pval = stats.wilcoxon(diff, zero_method="wilcox")
                    records.append({
                        "suite": f"speed_10uav_Sc{sc}",
                        "ref_method": ref,
                        "baseline": base,
                        "metric": metric,
                        "n_pairs": len(idx),
                        "mean_diff": float(np.mean(diff)),
                        "wilcoxon_stat": float(stat),
                        "p_value": float(pval),
                        "sig_0.05": bool(pval < 0.05),
                    })

    # 2. Paired across (uavs, seed) on scale transfer (20, 30, 50 UAVs; n=13 pairs)
    sub_sc = df_scale_all[df_scale_all["uavs"] >= 20]
    for ref in ["sgmarl", "sgmarl_noclass"]:
        ref_df = sub_sc[sub_sc["method"] == ref].set_index(["uavs", "seed"])
        for base in METHOD_ORDER:
            if base == ref:
                continue
            b_df = sub_sc[sub_sc["method"] == base].set_index(["uavs", "seed"])
            idx = ref_df.index.intersection(b_df.index)
            for metric, scale_f in [("pdr", 100.0), ("deadline_success_rate", 100.0)]:
                a = ref_df.loc[idx, metric].to_numpy() * scale_f
                b = b_df.loc[idx, metric].to_numpy() * scale_f
                diff = a - b
                stat, pval = (0.0, 1.0) if np.allclose(diff, 0) else stats.wilcoxon(diff, zero_method="wilcox")
                records.append({
                    "suite": "scale_20_30_50_ScA",
                    "ref_method": ref,
                    "baseline": base,
                    "metric": metric,
                    "n_pairs": len(idx),
                    "mean_diff": float(np.mean(diff)),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(pval),
                    "sig_0.05": bool(pval < 0.05),
                })

    wdf = pd.DataFrame(records)
    wdf.to_csv(TAB_DIR / "stage9_wilcoxon.csv", index=False)
    print(f"[SAVED] {TAB_DIR / 'stage9_wilcoxon.csv'} ({len(wdf)} tests)")
    return wdf


def plot_speed_sweep(summary: pd.DataFrame, scenario: str, stem: str):
    sub = summary[(summary["scenario"] == scenario) & (summary["uavs"] == 10)]
    panels = [
        ("pdr_mean_pct", "pdr_ci95_pct", "Packet Delivery Ratio (%)"),
        ("delay_mean_ms", "delay_ci95_ms", "Average End-to-End Delay (ms)"),
        ("dsr_mean_pct", "dsr_ci95_pct", "Deadline Success Rate (%)"),
        ("ctrl_mean_mb", "ctrl_ci95_mb", "Control Overhead (MB)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True)
    axes = axes.ravel()

    for ax, (mcol, ccol, ylabel) in zip(axes, panels):
        for m in METHOD_ORDER:
            g = sub[sub["method"] == m].sort_values("speed_mps")
            if g.empty:
                continue
            st = STYLES[m]
            ax.errorbar(
                g["speed_mps"], g[mcol], yerr=g[ccol],
                label=LABELS[m], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=st["lw"], capsize=3, markersize=5
            )
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20, 30])
    axes[2].set_xlabel("Max UAV Speed (m/s)")
    axes[3].set_xlabel("Max UAV Speed (m/s)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=True)
    title_sc = "Scenario A (Emergency Coverage)" if scenario == "A" else "Scenario B (Precision Agriculture)"
    fig.suptitle(f"{title_sc} — 10 UAVs (Mean ± 95% CI, 5 seeds)", y=1.08, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, stem)


def plot_scale_transfer(summary: pd.DataFrame):
    sub = summary[(summary["scenario"] == "A") & (summary["speed_mps"] == 10)]
    panels = [
        ("pdr_mean_pct", "pdr_ci95_pct", "Packet Delivery Ratio (%)"),
        ("delay_mean_ms", "delay_ci95_ms", "Average End-to-End Delay (ms)"),
        ("ctrl_mean_mb", "ctrl_ci95_mb", "Control Overhead (MB)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=True)
    for ax, (mcol, ccol, ylabel) in zip(axes, panels):
        for m in METHOD_ORDER:
            g = sub[sub["method"] == m].sort_values("uavs")
            if g.empty:
                continue
            st = STYLES[m]
            ax.errorbar(
                g["uavs"], g[mcol], yerr=g[ccol],
                label=LABELS[m], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=st["lw"], capsize=3, markersize=5
            )
        ax.set_xlabel("Number of UAVs (Zero-Shot Transfer from 10 UAVs)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([10, 20, 30, 50])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), frameon=True)
    fig.suptitle("Zero-Shot Scale Transfer (Scenario A, 10 m/s — Trained on 10 UAVs Only)", y=1.20, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig3_scale_transfer")


def plot_ablation(summary: pd.DataFrame):
    methods = ["sgmarl", "sgmarl_noclass", "sgmarl_nobackup", "mappo_mlp", "dqn"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, sc, title in [
        (axes[0], "A", "Scenario A (Emergency, 10 UAVs)"),
        (axes[1], "B", "Scenario B (Agriculture, 10 UAVs)"),
    ]:
        sub = summary[(summary["scenario"] == sc) & (summary["uavs"] == 10)]
        speeds = [5, 10, 20, 30]
        x = np.arange(len(speeds))
        w = 0.16
        for i, m in enumerate(methods):
            g = sub[sub["method"] == m].set_index("speed_mps").reindex(speeds)
            ax.bar(
                x + (i - 2) * w, g["dsr_mean_pct"], width=w,
                yerr=g["dsr_ci95_pct"], capsize=2,
                label=LABELS[m], color=STYLES[m]["color"], alpha=0.9
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s} m/s" for s in speeds])
        ax.set_ylabel("Deadline Success Rate (%)")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), frameon=True)
    fig.suptitle("Ablation Study: GNN, Backup Forwarding, and Multi-Class QoS", y=1.14, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig4_ablation_dsr")


def plot_per_class_qos():
    # Exact locked Stage 8 per-class metrics (10 UAVs, Seed 1)
    groups = [
        ("ScA 5 m/s\nAlert (100ms)",   91.11, 70.00, 18.30,  86.52),
        ("ScA 5 m/s\nVoice (150ms)",   62.18, 43.16,  9.96, 150.00),
        ("ScA 5 m/s\nVideo (250ms)",   31.90, 50.16, 274.99, 192.33),
        ("ScA 30 m/s\nAlert (100ms)",  59.28, 38.74, 28.17, 187.82),
        ("ScA 30 m/s\nVoice (150ms)",  64.91, 50.39, 32.83, 135.34),
        ("ScB 5 m/s\nDisease (200ms)", 98.18, 90.00,  3.26, 229.11),
        ("ScB 5 m/s\nSensor (1000ms)", 74.52, 72.20, 81.34, 151.06),
        ("ScB 5 m/s\nImage (5000ms)",  63.43, 61.18, 198.74, 220.61),
    ]
    labels = [g[0] for g in groups]
    sg_dsr = [g[1] for g in groups]
    nc_dsr = [g[2] for g in groups]
    sg_dly = [g[3] for g in groups]
    nc_dly = [g[4] for g in groups]

    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)

    ax1.bar(x - w/2, sg_dsr, w, label="SG-MARL (Multi-Class + CoDel)", color="#d62728")
    ax1.bar(x + w/2, nc_dsr, w, label="SG-MARL (Class-Blind)", color="#ff7f0e")
    ax1.set_ylabel("Deadline Success Rate (%)")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="upper right")
    ax1.set_title("Per-Class QoS Performance: Multi-Class SG-MARL vs. Class-Blind Baseline")

    ax2.bar(x - w/2, sg_dly, w, label="SG-MARL (Multi-Class + CoDel)", color="#d62728")
    ax2.bar(x + w/2, nc_dly, w, label="SG-MARL (Class-Blind)", color="#ff7f0e")
    ax2.set_ylabel("Average Delay (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "fig5_per_class_qos")


def main():
    df_speed = pd.read_csv(RAW / "stage9_speed.csv")
    df_scale = pd.read_csv(RAW / "stage9_scale.csv")
    df_scale50 = pd.read_csv(RAW / "stage9_scale50.csv")

    df_all = pd.concat([df_speed, df_scale, df_scale50], ignore_index=True)
    df_all.to_csv(RAW / "stage9_master_all.csv", index=False)
    print(f"[MERGED] {len(df_all)} total rows -> {RAW / 'stage9_master_all.csv'}")

    summary = build_summary_tables(df_all)
    wdf = run_wilcoxon_tests(df_speed, pd.concat([df_scale, df_scale50], ignore_index=True))

    plot_speed_sweep(summary, "A", "fig1_speed_scenarioA")
    plot_speed_sweep(summary, "B", "fig2_speed_scenarioB")
    plot_scale_transfer(summary)
    plot_ablation(summary)
    plot_per_class_qos()

    print("\n=== KEY WILCOXON SIGNED-RANK TESTS (SG-MARL vs. Baselines, PDR) ===")
    key = wdf[(wdf["ref_method"] == "sgmarl") & (wdf["metric"] == "pdr")]
    print(key[["suite", "baseline", "n_pairs", "mean_diff", "p_value", "sig_0.05"]].to_string(index=False))


if __name__ == "__main__":
    main()
