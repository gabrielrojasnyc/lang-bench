"""Times every implementation, one process at a time, and writes results/measurements.json.

Each configuration runs in RUNS fresh processes. Runs are interleaved so that slow drift in the machine
affects every language equally. report.py discards the first run and averages the rest.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from languages import LANGUAGES, MODELS, ROOT, Language

RUNS = 5
STEPS = 256
FAST_CORES = "15-19"  # Cortex-X925
MODEL = MODELS / "stories15M.bin"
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
    while (busy := cpu_busy_fraction()) > MAX_BUSY:
        if time.monotonic() > deadline:
            sys.exit(f"machine is {busy:.0%} busy, refusing to benchmark")


def execute(language: Language, kernel: str, output_dir: Path) -> dict:
    """Runs one benchmark process and returns what it measured."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tool_output, trace_path = output_dir / "tool", output_dir / "trace.json"
    env = os.environ | {
        "LANG_BENCH_MODEL": str(MODEL),
        "LANG_BENCH_KERNEL": kernel,
        "LANG_BENCH_TRACE": str(trace_path),
        "LANG_BENCH_TOOL_OUTPUT": str(tool_output),
        "CRITERION_HOME": str(tool_output),
    }
    result = subprocess.run(
        ["taskset", "-c", FAST_CORES, *language.bench(tool_output)],
        cwd=language.directory, env=env, capture_output=True, text=True,
    )
    (output_dir / "stdout.txt").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"{language.name} {kernel} failed:\n{(result.stdout + result.stderr)[-1500:]}")

    trace = json.loads(trace_path.read_text())
    return {
        "language": language.name,
        "tool": language.tool,
        "kernel": kernel,
        "generation_seconds": language.read_seconds(tool_output, result.stdout),
        "token_ns": trace["token_ns"][-language.timed_generations :],
        "peak_memory_kb": trace["peak_memory_kb"],
        "tokens": trace["tokens"],
    }


def validate(measurement: dict, language: Language, expected_tokens: list[int]) -> None:
    """The tool's clock and our own per-token clock must tell the same story."""
    label = f"{language.name} {measurement['kernel']}"
    seconds, token_ns = measurement["generation_seconds"], measurement["token_ns"]
    if measurement["tokens"] != expected_tokens:
        raise RuntimeError(f"{label}: benchmark produced different tokens from the reference")
    if len(seconds) != language.timed_generations or [len(g) for g in token_ns] != [STEPS] * len(seconds):
        raise RuntimeError(f"{label}: expected {language.timed_generations} generations, tool reported {len(seconds)}")
    own_mean = statistics.mean(sum(generation) for generation in token_ns) / 1e9
    disagreement = abs(own_mean / statistics.mean(seconds) - 1)
    if disagreement > MAX_CLOCK_DISAGREEMENT:
        raise RuntimeError(f"{label}: {language.tool} and the token clock disagree by {disagreement:.1%}")


def reference_tokens() -> list[int]:
    command = [ROOT / "reference/build/reference", MODEL, str(STEPS)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return [int(token) for token in output.split("\n", 1)[0].split()]


def environment() -> dict:
    def first_line(*command: str) -> str:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return (result.stdout or result.stderr).strip().split("\n")[0]

    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": "NVIDIA GB10 (DGX Spark)",
        "cores": f"{FAST_CORES} (Cortex-X925)",
        "kernel": platform.release(),
        "governor": Path("/sys/devices/system/cpu/cpu15/cpufreq/scaling_governor").read_text().strip(),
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
    runs = args.runs
    languages = LANGUAGES
    kept = []
    if args.only:
        names = set(args.only.split(","))
        languages = [language for language in LANGUAGES if language.name in names]
        if len(languages) != len(names):
            parser.error(f"unknown language in: {args.only}")
        saved = json.loads((RESULTS / "measurements.json").read_text())["measurements"]
        kept = [measurement for measurement in saved if measurement["language"] not in names]

    expected_tokens = reference_tokens()
    raw = RESULTS / "raw" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    measurements = []
    for run in range(1, runs + 1):
        for language in languages:
            for kernel in language.kernels:
                wait_until_idle()
                measurement = execute(language, kernel, raw / f"run{run}-{language.name}-{kernel}")
                validate(measurement, language, expected_tokens)
                measurements.append({"run": run} | measurement)
                rate = STEPS / statistics.mean(measurement["generation_seconds"])
                print(f"run {run}/{runs}  {language.name:<8} {kernel:<13} {rate:8.1f} tokens/s", flush=True)

    payload = {"environment": environment(), "steps": STEPS, "measurements": kept + measurements}
    (RESULTS / "measurements.json").write_text(json.dumps(payload))
    print(f"wrote {RESULTS / 'measurements.json'}")


if __name__ == "__main__":
    main()
