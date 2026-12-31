"""The two workloads, how to run each implementation, and how to read what its benchmark tool reports."""

import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMPLEMENTATIONS = ROOT / "implementations"
MODELS = ROOT.parent / "models"
DATA = ROOT / "data"
ROUNDS = 10


@dataclass(frozen=True)
class Workload:
    name: str
    item: str
    items_per_round: int
    model: Path
    input: Path


DETECTION = Workload("detection", "image", 100, MODELS / "yolov8n.onnx", DATA / "photos.rgb")
GENERATION = Workload("generation", "token", 256, MODELS / "qwen3-1.7b-q8_0.gguf", DATA / "prompts.txt")
WORKLOADS = [DETECTION, GENERATION]


@dataclass(frozen=True)
class Language:
    name: str
    tool: str
    directory: Path
    # Given the workload name, the warmup rounds, and the path where the tool should write its own results.
    command: Callable[[str, int, Path], list[str]]
    # Reads seconds per timed round from that path and the captured stdout.
    read_seconds: Callable[[Path, str], list[float]]


def google_benchmark(output: Path, _: str) -> list[float]:
    runs = json.loads(output.read_text())["benchmarks"]
    return [run["real_time"] / 1e3 for run in runs if run["run_type"] == "iteration"]


def criterion(output: Path, _: str) -> list[float]:
    sample = json.loads((output / "lang-bench/round/new/sample.json").read_text())
    return [ns / iterations / 1e9 for ns, iterations in zip(sample["times"], sample["iters"], strict=True)]


def go_testing(_: Path, stdout: str) -> list[float]:
    return [float(ns) / 1e9 for ns in re.findall(r"^BenchmarkRound\S*\s+1\s+([\d.]+) ns/op", stdout, re.M)]


def jmh(output: Path, _: str) -> list[float]:
    [result] = json.loads(output.read_text())
    [samples] = result["primaryMetric"]["rawData"]
    return [ms / 1e3 for ms in samples]


def tinybench(output: Path, _: str) -> list[float]:
    return [ms / 1e3 for ms in json.loads(output.read_text())["samples_ms"]]


def pytest_benchmark(output: Path, _: str) -> list[float]:
    [result] = json.loads(output.read_text())["benchmarks"]
    return result["stats"]["data"]


LANGUAGES = [
    Language(
        "C++", "Google Benchmark", IMPLEMENTATIONS / "cpp",
        lambda workload, warmup, output: [
            f"build/{workload}_bench", f"--benchmark_out={output}", "--benchmark_out_format=json",
        ],
        google_benchmark,
    ),
    Language(
        "Rust", "Criterion", IMPLEMENTATIONS / "rust",
        lambda workload, warmup, output: ["cargo", "bench", "--quiet", "--offline", "--bench", workload],
        criterion,
    ),
    Language(
        "Go", "testing", IMPLEMENTATIONS / "go",
        lambda workload, warmup, output: [
            f"build/{workload}", "-test.run=^$", "-test.bench=.", "-test.benchtime=1x", f"-test.count={ROUNDS}",
        ],
        go_testing,
    ),
    Language(
        "Java", "JMH", IMPLEMENTATIONS / "java",
        lambda workload, warmup, output: [
            "java", "-cp", "target/classes:target/deps/*", "org.openjdk.jmh.Main",
            "-wi", str(warmup), "-rf", "json", "-rff", str(output),
        ],
        jmh,
    ),
    Language(
        "Node.js", "Tinybench", IMPLEMENTATIONS / "node",
        lambda workload, warmup, output: ["node", "src/bench.ts"],
        tinybench,
    ),
    Language(
        "Python", "pytest-benchmark", IMPLEMENTATIONS / "python",
        lambda workload, warmup, output: [
            ".venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--benchmark-json={output}",
        ],
        pytest_benchmark,
    ),
]


def execute(language: Language, workload: Workload, warmup: int, output: Path, prefix: tuple[str, ...] = ()) -> dict:
    """Runs one benchmark process and returns its trace, plus the seconds its tool measured for each round."""
    output.mkdir(parents=True, exist_ok=True)
    tool_output, trace_path = output / "tool", output / "trace.json"
    env = os.environ | {
        "LANG_BENCH_WORKLOAD": workload.name,
        "LANG_BENCH_MODEL": str(workload.model),
        "LANG_BENCH_INPUT": str(workload.input),
        "LANG_BENCH_WARMUP": str(warmup),
        "LANG_BENCH_TRACE": str(trace_path),
        "LANG_BENCH_TOOL_OUTPUT": str(tool_output),
        "CRITERION_HOME": str(tool_output),
    }
    result = subprocess.run(
        [*prefix, *language.command(workload.name, warmup, tool_output)],
        cwd=language.directory, env=env, capture_output=True, text=True,
    )
    (output / "stdout.txt").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"{language.name} {workload.name} failed:\n{(result.stdout + result.stderr)[-1500:]}")
    return json.loads(trace_path.read_text()) | {"round_seconds": language.read_seconds(tool_output, result.stdout)}
