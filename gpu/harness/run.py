"""Times every implementation, one process at a time, and writes results/measurements.json.

Each combination runs in RUNS fresh processes. Runs are interleaved so that slow drift in the machine affects
every language equally. report.py discards the first run and averages the rest.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import answers
import gpu
from languages import LANGUAGES, ROOT, ROUNDS, WORKLOADS, Language, Workload, execute

RUNS = 5
WARMUP = 10
FAST_CORES = "15-19"  # Cortex-X925
RESULTS = ROOT / "results"

MAX_BUSY = 0.02
IDLE_TIMEOUT_SECONDS = 60
MAX_CLOCK_DISAGREEMENT = 0.02


def cpu_busy_fraction(seconds: float = 1.0) -> float:
    def snapshot() -> tuple[int, int]:
        fields = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
        return sum(fields), fields[3] + fields[4]  # idle + iowait

    total_before, idle_before = snapshot()
    time.sleep(seconds)
    total_after, idle_after = snapshot()
    return 1 - (idle_after - idle_before) / (total_after - total_before)


def wait_until_idle() -> None:
    deadline = time.monotonic() + IDLE_TIMEOUT_SECONDS
    while (busy := cpu_busy_fraction()) > MAX_BUSY or gpu.processes():
        if time.monotonic() > deadline:
            sys.exit(f"CPU is {busy:.0%} busy, GPU processes: {gpu.processes()}. Refusing to benchmark")


def measure(language: Language, workload: Workload, output: Path, expected: list[list]) -> dict:
    with gpu.Monitor() as monitor:
        trace = execute(language, workload, WARMUP, output, prefix=("taskset", "-c", FAST_CORES))
    if problem := answers.mismatch(workload, trace["rounds"], expected):
        raise RuntimeError(f"{language.name} {workload.name}: {problem}")

    timed = trace["rounds"][-ROUNDS:]
    window = timed[0]["started_at_ms"], timed[-1]["started_at_ms"] + sum(timed[-1]["item_ns"]) / 1e6
    measurement = {
        "language": language.name,
        "tool": language.tool,
        "workload": workload.name,
        "round_seconds": trace["round_seconds"],
        "item_ns": [recorded["item_ns"] for recorded in timed],
        "engine_ns": [recorded["engine_ns"] for recorded in timed],
        "peak_memory_kb": trace["peak_memory_kb"],
        "gpu": monitor.summary(*window),
    }
    check_clocks(measurement, workload)
    return measurement


def check_clocks(measurement: dict, workload: Workload) -> None:
    """The tool's clock and our own clock per image or token must tell the same story."""
    label = f"{measurement['language']} {workload.name}"
    seconds, item_ns = measurement["round_seconds"], measurement["item_ns"]
    if len(seconds) != ROUNDS or [len(r) for r in item_ns] != [workload.items_per_round] * ROUNDS:
        raise RuntimeError(f"{label}: expected {ROUNDS} full rounds, the tool reported {len(seconds)}")
    own_mean = statistics.mean(sum(r) for r in item_ns) / 1e9
    disagreement = abs(own_mean / statistics.mean(seconds) - 1)
    if disagreement > MAX_CLOCK_DISAGREEMENT:
        raise RuntimeError(f"{label}: {measurement['tool']} and our own clock disagree by {disagreement:.1%}")


def environment() -> dict:
    def first_line(*command: str) -> str:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return (result.stdout or result.stderr).strip().split("\n")[0]

    [[driver]] = gpu.query("--query-gpu=driver_version")
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": "NVIDIA GB10 (DGX Spark)",
        "cores": f"{FAST_CORES} (Cortex-X925)",
        "kernel": platform.release(),
        "GPU driver": driver,
        "engines": "ONNX Runtime 1.32.0 with cuDNN 9.29.0, llama.cpp 1.3.0",
        "models": "YOLOv8n (32-bit), Qwen3 1.7B (8-bit)",
        "C++": first_line("g++", "--version"),
        "Rust": first_line("rustc", "--version"),
        "Go": first_line("go", "version"),
        "Java": first_line("java", "-version"),
        "Node.js": first_line("node", "--version"),
        "Python": platform.python_version(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--only", help="comma-separated languages to rerun, keeping the other saved measurements")
    args = parser.parse_args()
    languages, kept = LANGUAGES, []
    if args.only:
        names = set(args.only.split(","))
        languages = [language for language in LANGUAGES if language.name in names]
        if len(languages) != len(names):
            parser.error(f"unknown language in: {args.only}")
        saved = json.loads((RESULTS / "measurements.json").read_text())["measurements"]
        kept = [measurement for measurement in saved if measurement["language"] not in names]

    expected = {workload.name: answers.load(workload) for workload in WORKLOADS}
    raw = RESULTS / "raw" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    measurements = []
    for run in range(1, args.runs + 1):
        for workload in WORKLOADS:
            for language in languages:
                wait_until_idle()
                output = raw / f"run{run}-{language.name}-{workload.name}"
                measurement = measure(language, workload, output, expected[workload.name])
                measurements.append({"run": run} | measurement)
                rate = workload.items_per_round / statistics.mean(measurement["round_seconds"])
                print(f"run {run}/{args.runs}  {workload.name:<11} {language.name:<8} {rate:7.1f} {workload.item}s/s", flush=True)

    payload = {"environment": environment(), "measurements": kept + measurements}
    (RESULTS / "measurements.json").write_text(json.dumps(payload))
    print(f"wrote {RESULTS / 'measurements.json'}")


if __name__ == "__main__":
    main()
