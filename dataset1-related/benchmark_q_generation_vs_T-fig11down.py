import contextlib
import csv
import io
import os
from pathlib import Path
import statistics
import time

import matplotlib.pyplot as plt

from simple import find_optimal_Q


REPEATS = 5
CHANNEL_OPTIONS = [3, 5, 7]
T_VALUES = list(range(1, 31))
FIXED_TASK = {
    "loss_rsecurity_T": 5,
    "loss_csecurity_T": 65,
    "task": 16,
}

OUTPUT_DIR = Path("benchmark_outputs")
CSV_PATH = OUTPUT_DIR / "q_generation_vs_T_results.csv"
PLOT_PATH = OUTPUT_DIR / "q_generation_vs_T_curve.png"
CPU_SHARE_PLOT_PATH = OUTPUT_DIR / "q_generation_vs_T_cpu_share_curve.png"


def measure_block(workload):
    cpu_start = time.process_time()
    start = time.perf_counter()
    result = workload()
    elapsed = time.perf_counter() - start
    cpu_time = time.process_time() - cpu_start
    logical_cpus = os.cpu_count() or 1
    cpu_utilization_pct = (cpu_time / elapsed * 100.0) if elapsed > 0 else 0.0
    cpu_system_share_pct = cpu_utilization_pct / logical_cpus
    return {
        "result": result,
        "elapsed": elapsed,
        "cpu_time_seconds": cpu_time,
        "cpu_utilization_pct": cpu_utilization_pct,
        "cpu_system_share_pct": cpu_system_share_pct,
    }


def run_baseline_once():
    def baseline_workload():
        with contextlib.redirect_stdout(io.StringIO()):
            return None

    return measure_block(baseline_workload)


def run_once(T_value, active_channels):
    def solver_workload():
        with contextlib.redirect_stdout(io.StringIO()):
            return find_optimal_Q(
                FIXED_TASK["loss_rsecurity_T"],
                FIXED_TASK["loss_csecurity_T"],
                FIXED_TASK["task"],
                T_value,
                active_channels=active_channels,
            )

    run_result = measure_block(solver_workload)
    q = run_result.pop("result")
    run_result["success"] = q is not None
    return run_result


def summarize_samples(samples):
    return {
        "avg": statistics.mean(samples),
        "min": min(samples),
        "max": max(samples),
    }


def benchmark_one_T(T_value, active_channels, repeats=REPEATS):
    durations = []
    cpu_times = []
    cpu_utilizations = []
    cpu_system_shares = []
    baseline_durations = []
    baseline_cpu_times = []
    baseline_cpu_utilizations = []
    baseline_cpu_system_shares = []
    successes = 0

    for _ in range(repeats):
        baseline_result = run_baseline_once()
        baseline_durations.append(baseline_result["elapsed"])
        baseline_cpu_times.append(baseline_result["cpu_time_seconds"])
        baseline_cpu_utilizations.append(baseline_result["cpu_utilization_pct"])
        baseline_cpu_system_shares.append(baseline_result["cpu_system_share_pct"])

        run_result = run_once(T_value, active_channels)
        durations.append(run_result["elapsed"])
        cpu_times.append(run_result["cpu_time_seconds"])
        cpu_utilizations.append(run_result["cpu_utilization_pct"])
        cpu_system_shares.append(run_result["cpu_system_share_pct"])
        successes += int(run_result["success"])

    duration_stats = summarize_samples(durations)
    cpu_time_stats = summarize_samples(cpu_times)
    cpu_utilization_stats = summarize_samples(cpu_utilizations)
    cpu_system_share_stats = summarize_samples(cpu_system_shares)
    baseline_duration_stats = summarize_samples(baseline_durations)
    baseline_cpu_time_stats = summarize_samples(baseline_cpu_times)
    baseline_cpu_utilization_stats = summarize_samples(baseline_cpu_utilizations)
    baseline_cpu_system_share_stats = summarize_samples(baseline_cpu_system_shares)

    avg_cpu_time_delta = cpu_time_stats["avg"] - baseline_cpu_time_stats["avg"]
    avg_cpu_utilization_delta = (
        cpu_utilization_stats["avg"] - baseline_cpu_utilization_stats["avg"]
    )
    avg_cpu_system_share_delta = (
        cpu_system_share_stats["avg"] - baseline_cpu_system_share_stats["avg"]
    )

    result = {
        "active_channels": active_channels,
        "T": T_value,
        "loss_rsecurity_T": FIXED_TASK["loss_rsecurity_T"],
        "loss_csecurity_T": FIXED_TASK["loss_csecurity_T"],
        "task": FIXED_TASK["task"],
        "repeats": repeats,
        "avg_time_seconds": duration_stats["avg"],
        "min_time_seconds": duration_stats["min"],
        "max_time_seconds": duration_stats["max"],
        "avg_cpu_time_seconds": cpu_time_stats["avg"],
        "min_cpu_time_seconds": cpu_time_stats["min"],
        "max_cpu_time_seconds": cpu_time_stats["max"],
        "avg_cpu_utilization_pct": cpu_utilization_stats["avg"],
        "min_cpu_utilization_pct": cpu_utilization_stats["min"],
        "max_cpu_utilization_pct": cpu_utilization_stats["max"],
        "avg_cpu_system_share_pct": cpu_system_share_stats["avg"],
        "min_cpu_system_share_pct": cpu_system_share_stats["min"],
        "max_cpu_system_share_pct": cpu_system_share_stats["max"],
        "baseline_avg_time_seconds": baseline_duration_stats["avg"],
        "baseline_min_time_seconds": baseline_duration_stats["min"],
        "baseline_max_time_seconds": baseline_duration_stats["max"],
        "baseline_avg_cpu_time_seconds": baseline_cpu_time_stats["avg"],
        "baseline_min_cpu_time_seconds": baseline_cpu_time_stats["min"],
        "baseline_max_cpu_time_seconds": baseline_cpu_time_stats["max"],
        "baseline_avg_cpu_utilization_pct": baseline_cpu_utilization_stats["avg"],
        "baseline_min_cpu_utilization_pct": baseline_cpu_utilization_stats["min"],
        "baseline_max_cpu_utilization_pct": baseline_cpu_utilization_stats["max"],
        "baseline_avg_cpu_system_share_pct": baseline_cpu_system_share_stats["avg"],
        "baseline_min_cpu_system_share_pct": baseline_cpu_system_share_stats["min"],
        "baseline_max_cpu_system_share_pct": baseline_cpu_system_share_stats["max"],
        "avg_cpu_time_delta_seconds": avg_cpu_time_delta,
        "avg_cpu_utilization_delta_pct": avg_cpu_utilization_delta,
        "avg_cpu_system_share_delta_pct": avg_cpu_system_share_delta,
        "success_rate": successes / repeats,
    }

    print(
        (
            "channels={} T={} avg_time={:.4f}s avg_cpu={:.2f}% "
            "baseline_cpu={:.2f}% cpu_delta={:.2f}% success_rate={:.0%}"
        ).format(
            active_channels,
            T_value,
            result["avg_time_seconds"],
            result["avg_cpu_utilization_pct"],
            result["baseline_avg_cpu_utilization_pct"],
            result["avg_cpu_utilization_delta_pct"],
            result["success_rate"],
        )
    )
    return result


def run_benchmark():
    results = []

    print("Q generation time benchmark versus T")
    print("Solver logs are muted so only benchmark statistics are shown.")
    print(f"fixed task params = {FIXED_TASK}")
    print(f"channel options = {CHANNEL_OPTIONS}")
    print(f"T range = {T_VALUES[0]} to {T_VALUES[-1]}")
    print(f"repeats per case = {REPEATS}")
    print("Primary CPU metric = avg_cpu_system_share_pct.")

    for active_channels in CHANNEL_OPTIONS:
        print("\n" + "=" * 80)
        print(f"active channels = {active_channels}")
        print("=" * 80)
        for T_value in T_VALUES:
            results.append(benchmark_one_T(T_value, active_channels))

    return results


def save_results_csv(results):
    OUTPUT_DIR.mkdir(exist_ok=True)
    fieldnames = [
        "active_channels",
        "T",
        "loss_rsecurity_T",
        "loss_csecurity_T",
        "task",
        "repeats",
        "avg_time_seconds",
        "min_time_seconds",
        "max_time_seconds",
        "avg_cpu_time_seconds",
        "min_cpu_time_seconds",
        "max_cpu_time_seconds",
        "avg_cpu_utilization_pct",
        "min_cpu_utilization_pct",
        "max_cpu_utilization_pct",
        "avg_cpu_system_share_pct",
        "min_cpu_system_share_pct",
        "max_cpu_system_share_pct",
        "baseline_avg_time_seconds",
        "baseline_min_time_seconds",
        "baseline_max_time_seconds",
        "baseline_avg_cpu_time_seconds",
        "baseline_min_cpu_time_seconds",
        "baseline_max_cpu_time_seconds",
        "baseline_avg_cpu_utilization_pct",
        "baseline_min_cpu_utilization_pct",
        "baseline_max_cpu_utilization_pct",
        "baseline_avg_cpu_system_share_pct",
        "baseline_min_cpu_system_share_pct",
        "baseline_max_cpu_system_share_pct",
        "avg_cpu_time_delta_seconds",
        "avg_cpu_utilization_delta_pct",
        "avg_cpu_system_share_delta_pct",
        "success_rate",
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def load_results_csv():
    rows = []
    with CSV_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            rows.append(
                {
                    "active_channels": int(row["active_channels"]),
                    "T": int(row["T"]),
                    "avg_time_seconds": float(row["avg_time_seconds"]),
                    "avg_cpu_utilization_pct": float(row["avg_cpu_utilization_pct"]),
                    "avg_cpu_system_share_pct": float(row["avg_cpu_system_share_pct"]),
                }
            )
    return rows


def save_plot():
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = load_results_csv()
    fig, ax = plt.subplots(figsize=(14, 4.2), constrained_layout=True)
    colors = {3: "#1f77b4", 5: "#ff7f0e", 7: "#d62728"}

    for active_channels in CHANNEL_OPTIONS:
        channel_rows = [
            row for row in results if row["active_channels"] == active_channels
        ]
        channel_rows.sort(key=lambda row: row["T"])
        x_values = [row["T"] for row in channel_rows]
        y_values = [row["avg_time_seconds"] for row in channel_rows]
        ax.plot(
            x_values,
            y_values,
            marker="o",
            markersize=10,
            linewidth=3.5,
            color=colors[active_channels],
            label=f"{active_channels} channels",
        )

    ax.set_xlabel("Number of Time Slots", fontsize=25)
    ax.set_ylabel("Generation Time (s)", fontsize=25)
    ax.tick_params(axis="both", labelsize=15)
    base_y = [0.0, 0.2, 0.4, 0.6]
    special_y = [0.05, 0.7]
    all_y = sorted(set(base_y + special_y))
    ax.set_ylim(0.0, 0.73)
    ax.set_yticks(all_y)
    ax.set_yticklabels([f"{value:g}" for value in all_y], fontsize=20)
    ax.grid(True, linestyle="-", linewidth=0.8, alpha=0.45)
    for y_value in special_y:
        ax.axhline(
            y=y_value,
            color="#7f7f7f",
            linewidth=1.0,
            linestyle="-",
            alpha=0.8,
            zorder=0,
        )
    ax.legend(loc="upper right", fontsize=20, frameon=True)

    fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_cpu_share_plot():
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = load_results_csv()
    fig, ax = plt.subplots(figsize=(14, 4.2), constrained_layout=True)
    colors = {3: "#1f77b4", 5: "#ff7f0e", 7: "#d62728"}

    for active_channels in CHANNEL_OPTIONS:
        channel_rows = [
            row for row in results if row["active_channels"] == active_channels
        ]
        channel_rows.sort(key=lambda row: row["T"])
        x_values = [row["T"] for row in channel_rows]
        y_values = [row["avg_cpu_system_share_pct"] for row in channel_rows]
        ax.plot(
            x_values,
            y_values,
            marker="o",
            markersize=10,
            linewidth=3.5,
            color=colors[active_channels],
            label=f"{active_channels} channels",
        )

    ax.set_xlabel("Number of Time Slots", fontsize=25)
    ax.set_ylabel("CPU System Share (%)", fontsize=25)
    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, linestyle="-", linewidth=0.8, alpha=0.45)
    ax.legend(loc="upper left", fontsize=20, frameon=True)

    fig.savefig(CPU_SHARE_PLOT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = run_benchmark()
    save_results_csv(results)
    save_plot()
    save_cpu_share_plot()

    print("\nSaved files:")
    print(CSV_PATH)
    print(PLOT_PATH)
    print(CPU_SHARE_PLOT_PATH)
