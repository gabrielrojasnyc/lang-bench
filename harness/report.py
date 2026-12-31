"""Turns results/measurements.json into results/results.csv, results/runs.csv, and results/results.md."""

import csv
import json
import statistics
from collections import defaultdict

from languages import ROOT

RESULTS = ROOT / "results"
DISCARDED_RUNS = 1
KERNEL_TITLES = {
    "plain": "Plain loop: the obvious code",
    "vectorizable": "Vectorizable loop: same math, arranged so a compiler can vectorize it",
}


def percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def summarize_run(measurement: dict, steps: int) -> dict:
    token_ns = [ns for generation in measurement["token_ns"] for ns in generation]
    return {
        "language": measurement["language"],
        "kernel": measurement["kernel"],
        "tool": measurement["tool"],
        "run": measurement["run"],
        "tokens_per_second": steps / statistics.mean(measurement["generation_seconds"]),
        "p50_ms": percentile(token_ns, 0.50) / 1e6,
        "p99_ms": percentile(token_ns, 0.99) / 1e6,
        "peak_memory_mb": measurement["peak_memory_kb"] / 1024,
    }


def average(runs: list[dict]) -> dict:
    kept = [run for run in runs if run["run"] > DISCARDED_RUNS]
    if not kept:
        raise SystemExit("not enough runs: the first is always discarded")
    rates = [run["tokens_per_second"] for run in kept]
    return {
        "language": runs[0]["language"],
        "kernel": runs[0]["kernel"],
        "tool": runs[0]["tool"],
        "runs_averaged": len(kept),
        "tokens_per_second": statistics.mean(rates),
        "tokens_per_second_min": min(rates),
        "tokens_per_second_max": max(rates),
        "p50_ms": statistics.mean(run["p50_ms"] for run in kept),
        "p99_ms": statistics.mean(run["p99_ms"] for run in kept),
        "peak_memory_mb": statistics.mean(run["peak_memory_mb"] for run in kept),
    }


def write_csv(path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value for key, value in row.items()})


def markdown(rows: list[dict], environment: dict) -> str:
    lines = []
    for kernel, title in KERNEL_TITLES.items():
        ranked = sorted((r for r in rows if r["kernel"] == kernel), key=lambda r: -r["tokens_per_second"])
        fastest = ranked[0]["tokens_per_second"]
        lines += [
            f"### {title}",
            "",
            "| Language | Tokens/s | Range across runs | Speed vs fastest | p50 per token | p99 per token | Peak memory |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in ranked:
            digits = 1 if r["tokens_per_second"] >= 10 else 2
            lines.append(
                f"| {r['language']} | {r['tokens_per_second']:.{digits}f} "
                f"| {r['tokens_per_second_min']:.{digits}f} to {r['tokens_per_second_max']:.{digits}f} "
                f"| {r['tokens_per_second'] / fastest:.1%} "
                f"| {r['p50_ms']:.2f} ms | {r['p99_ms']:.2f} ms | {r['peak_memory_mb']:.0f} MB |"
            )
        lines.append("")
    lines += ["### Environment", "", "| | |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in environment.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = json.loads((RESULTS / "measurements.json").read_text())
    runs = [summarize_run(measurement, payload["steps"]) for measurement in payload["measurements"]]
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["language"], run["kernel"]].append(run)
    rows = [average(group) for group in grouped.values()]

    write_csv(RESULTS / "runs.csv", runs)
    write_csv(RESULTS / "results.csv", rows)
    report = markdown(rows, payload["environment"])
    (RESULTS / "results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
