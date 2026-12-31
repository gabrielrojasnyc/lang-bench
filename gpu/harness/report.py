"""Turns results/measurements.json into results/results.csv, results/runs.csv, and results/results.md."""

import csv
import json
import statistics
from collections import defaultdict

from languages import ROOT, WORKLOADS, Workload

RESULTS = ROOT / "results"
DISCARDED_RUNS = 1
TITLES = {
    "detection": "Finding objects in 1,000 photos: YOLOv8n",
    "generation": "Writing text: Qwen3 1.7B, 256 tokens per prompt",
}
LABELS = ("language", "workload", "tool")


def percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def flatten(rounds: list[list[int]]) -> list[int]:
    return [ns for recorded in rounds for ns in recorded]


def summarize_run(measurement: dict) -> dict:
    [workload] = [w for w in WORKLOADS if w.name == measurement["workload"]]
    item_ns, engine_ns = flatten(measurement["item_ns"]), flatten(measurement["engine_ns"])
    gpu = measurement["gpu"]
    return {label: measurement[label] for label in LABELS} | {
        "run": measurement["run"],
        "items_per_second": workload.items_per_round / statistics.mean(measurement["round_seconds"]),
        "p50_ms": percentile(item_ns, 0.50) / 1e6,
        "p99_ms": percentile(item_ns, 0.99) / 1e6,
        "engine_ms": statistics.mean(engine_ns) / 1e6,
        "language_ms": (statistics.mean(item_ns) - statistics.mean(engine_ns)) / 1e6,
        "peak_memory_mb": measurement["peak_memory_kb"] / 1024,
        "gpu_memory_mb": float(gpu["memory_mb"]),
        "gpu_busy_percent": gpu["busy_percent"],
        "gpu_watts": gpu["watts"],
        "gpu_clock_mhz": gpu["clock_mhz"],
        "gpu_temperature_c": gpu["temperature_c"],
    }


def average(runs: list[dict]) -> dict:
    kept = [run for run in runs if run["run"] > DISCARDED_RUNS]
    if not kept:
        raise SystemExit("not enough runs: the first is always discarded")
    rates = [run["items_per_second"] for run in kept]
    row = {label: runs[0][label] for label in LABELS} | {
        "runs_averaged": len(kept),
        "items_per_second": statistics.mean(rates),
        "items_per_second_min": min(rates),
        "items_per_second_max": max(rates),
    }
    rest = [key for key in kept[0] if key not in row and key != "run"]
    return row | {key: statistics.mean(run[key] for run in kept) for key in rest}


def write_csv(path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value for key, value in row.items()})


def table(workload: Workload, rows: list[dict]) -> list[str]:
    ranked = sorted((r for r in rows if r["workload"] == workload.name), key=lambda r: -r["items_per_second"])
    fastest = ranked[0]["items_per_second"]
    lines = [
        f"### {TITLES[workload.name]}",
        "",
        f"| Language | {workload.item.capitalize()}s/s | Range across runs | Speed vs fastest | p50 | p99 "
        "| Time in GPU engine | Time in language | Peak memory | GPU busy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ranked:
        lines.append(
            f"| {r['language']} | {r['items_per_second']:.1f} "
            f"| {r['items_per_second_min']:.1f} to {r['items_per_second_max']:.1f} "
            f"| {r['items_per_second'] / fastest:.1%} "
            f"| {r['p50_ms']:.2f} ms | {r['p99_ms']:.2f} ms "
            f"| {r['engine_ms']:.2f} ms | {r['language_ms']:.2f} ms "
            f"| {r['peak_memory_mb']:.0f} MB | {r['gpu_busy_percent']:.0f}% |"
        )
    return [*lines, ""]


def main() -> None:
    payload = json.loads((RESULTS / "measurements.json").read_text())
    runs = [summarize_run(measurement) for measurement in payload["measurements"]]
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["language"], run["workload"]].append(run)
    rows = [average(group) for group in grouped.values()]

    write_csv(RESULTS / "runs.csv", runs)
    write_csv(RESULTS / "results.csv", rows)
    lines = [line for workload in WORKLOADS for line in table(workload, rows)]
    lines += ["### Environment", "", "| | |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in payload["environment"].items()]
    report = "\n".join(lines) + "\n"
    (RESULTS / "results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
