import contextlib
import csv
import io
from pathlib import Path
import statistics
import time

import matplotlib.pyplot as plt
import numpy as np

from simple import find_optimal_Q


REPEATS = 5
CHANNEL_OPTIONS = [3, 5, 7]
OUTPUT_DIR = Path("benchmark_outputs")
CSV_PATH = OUTPUT_DIR / "q_generation_channel_benchmark_results.csv"
PLOT_PATH = OUTPUT_DIR / "channel_difficulty_curve.png"

DIFFICULTY_CASES = [
    {
        "name": "1",
        "difficulty_rank": 1,
        "params": {
            "loss_rsecurity_T": 7,
            "loss_csecurity_T": 75,
            "task": 8,
            "T": 14,
        },
    },
    {
        "name": "2",
        "difficulty_rank": 2,
        "params": {
            "loss_rsecurity_T": 6,
            "loss_csecurity_T": 70,
            "task": 12,
            "T": 12,
        },
    },
    {
        "name": "3",
        "difficulty_rank": 3,
        "params": {
            "loss_rsecurity_T": 5,
            "loss_csecurity_T": 65,
            "task": 16,
            "T": 10,
        },
    },
    {
        "name": "4",
        "difficulty_rank": 4,
        "params": {
            "loss_rsecurity_T": 4,
            "loss_csecurity_T": 61,
            "task": 20,
            "T": 8,
        },
    },
    {
        "name": "5",
        "difficulty_rank": 5,
        "params": {
            "loss_rsecurity_T": 4,
            "loss_csecurity_T": 58,
            "task": 21,
            "T": 7,
        },
    },
    {
        "name": "6",
        "difficulty_rank": 6,
        "params": {
            "loss_rsecurity_T": 3.5,
            "loss_csecurity_T": 55,
            "task": 23,
            "T": 6,
        },
    },
    {
        "name": "7(impossible)",
        "difficulty_rank": 7,
        "params": {
            "loss_rsecurity_T": 3,
            "loss_csecurity_T": 51,
            "task": 28,
            "T": 5,
        },
    },
]


def run_once(params, active_channels):
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        q = find_optimal_Q(
            params["loss_rsecurity_T"],
            params["loss_csecurity_T"],
            params["task"],
            params["T"],
            active_channels=active_channels,
        )
    elapsed = time.perf_counter() - start
    return elapsed, q is not None


def benchmark_case(case, active_channels, repeats=REPEATS):
    durations = []
    successes = 0

    for _ in range(repeats):
        elapsed, success = run_once(case["params"], active_channels)
        durations.append(elapsed)
        successes += int(success)

    result = {
        "difficulty_name": case["name"],
        "difficulty_rank": case["difficulty_rank"],
        "active_channels": active_channels,
        "loss_rsecurity_T": case["params"]["loss_rsecurity_T"],
        "loss_csecurity_T": case["params"]["loss_csecurity_T"],
        "task": case["params"]["task"],
        "T": case["params"]["T"],
        "repeats": repeats,
        "avg_time_seconds": statistics.mean(durations),
        "p25_time_seconds": float(np.percentile(durations, 25)),
        "p50_time_seconds": float(np.percentile(durations, 50)),
        "p75_time_seconds": float(np.percentile(durations, 75)),
        "min_time_seconds": min(durations),
        "max_time_seconds": max(durations),
        "success_rate": successes / repeats,
    }

    print(
        f"\nchannels={active_channels}, difficulty={case['name']}, "
        f"params={case['params']}"
    )
    print(
        "avg_time={:.4f}s min_time={:.4f}s max_time={:.4f}s success_rate={:.0%}".format(
            result["avg_time_seconds"],
            result["min_time_seconds"],
            result["max_time_seconds"],
            result["success_rate"],
        )
    )

    return result


def run_benchmark():
    results = []

    print("Q generation time benchmark by active channel count")
    print("Solver logs are muted so only benchmark statistics are shown.")
    print(f"channel options = {CHANNEL_OPTIONS}")
    print(f"repeats per case = {REPEATS}")

    for active_channels in CHANNEL_OPTIONS:
        print("\n" + "=" * 80)
        print(f"active channels = {active_channels}")
        print("=" * 80)

        for case in DIFFICULTY_CASES:
            results.append(benchmark_case(case, active_channels))

    return results


def save_results_csv(results):
    OUTPUT_DIR.mkdir(exist_ok=True)
    fieldnames = [
        "difficulty_name",
        "difficulty_rank",
        "active_channels",
        "loss_rsecurity_T",
        "loss_csecurity_T",
        "task",
        "T",
        "repeats",
        "avg_time_seconds",
        "p25_time_seconds",
        "p50_time_seconds",
        "p75_time_seconds",
        "min_time_seconds",
        "max_time_seconds",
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
                    "difficulty_name": row["difficulty_name"],
                    "difficulty_rank": int(row["difficulty_rank"]),
                    "active_channels": int(row["active_channels"]),
                    "avg_time_seconds": float(row["avg_time_seconds"]),
                }
            )
    return rows


def save_plot():
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = load_results_csv()
    fig, ax = plt.subplots(figsize=(14, 4.2), constrained_layout=True)

    difficulty_pairs = sorted(
        {(row["difficulty_rank"], row["difficulty_name"]) for row in results},
        key=lambda item: item[0],
    )
    x_values = [rank for rank, _name in difficulty_pairs]
    difficulty_labels = [name for _rank, name in difficulty_pairs]
    colors = {3: "#1f77b4", 5: "#ff7f0e", 7: "#d62728"}

    for active_channels in CHANNEL_OPTIONS:
        channel_rows = [
            row for row in results if row["active_channels"] == active_channels
        ]
        channel_rows.sort(key=lambda row: row["difficulty_rank"])
        x_series = [row["difficulty_rank"] for row in channel_rows]
        y_series = [row["avg_time_seconds"] for row in channel_rows]
        ax.plot(
            x_series,
            y_series,
            marker="o",
            markersize=10,
            linewidth=3.5,
            color=colors[active_channels],
            label=f"{active_channels} channels",
        )

    ax.set_xlabel("Task Difficulty Level", fontsize=25)
    ax.set_ylabel("Generation Time (s)", fontsize=25)
    ax.set_xticks(x_values)
    ax.set_xticklabels(difficulty_labels, fontsize=20)
    base_y = [0.0, 0.2, 0.4, 0.6]
    special_y = [0.05, 0.7]
    all_y = sorted(set(base_y + special_y))
    ax.set_ylim(0.0, 0.8)
    ax.set_yticks(all_y)
    ax.set_yticklabels([f"{value:g}" for value in all_y], fontsize=20)
    ax.tick_params(axis="y", labelsize=15)
    ax.grid(True, axis="x", linestyle="-", linewidth=0.8, alpha=0.45)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.8, alpha=0.45)

    for y_value in (0.05, 0.7):
        ax.axhline(y=y_value, color="#7f7f7f", linewidth=1.0, linestyle="-", alpha=0.8, zorder=0)

    ax.legend(loc="upper left", fontsize=20, frameon=True)

    fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # results = run_benchmark()
    # save_results_csv(results)
    save_plot()

    print("\nSaved files:")
    print(CSV_PATH)
    print(PLOT_PATH)
