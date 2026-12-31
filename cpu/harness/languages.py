"""How to run each implementation, and how to read what its benchmark tool reports."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMPLEMENTATIONS = ROOT / "implementations"
MODELS = ROOT.parent / "models"
JAVA_CLASSPATH = "target/classes:target/deps/*"


@dataclass(frozen=True)
class Language:
    name: str
    tool: str
    kernels: tuple[str, ...]
    # Appended with: <model> <kernel> <steps>
    tokens: list[str]
    # Given the path where the tool should write its own results.
    bench: Callable[[Path], list[str]]
    # Reads seconds per timed generation from that path and the captured stdout.
    read_seconds: Callable[[Path, str], list[float]]
    timed_generations: int
    directory: Path


def google_benchmark(output: Path, _: str) -> list[float]:
    runs = json.loads(output.read_text())["benchmarks"]
    return [run["real_time"] / 1e3 for run in runs if run["run_type"] == "iteration"]


def criterion(output: Path, _: str) -> list[float]:
    sample = json.loads((output / "lang-bench/generation/new/sample.json").read_text())
    return [ns / iterations / 1e9 for ns, iterations in zip(sample["times"], sample["iters"], strict=True)]


def go_testing(_: Path, stdout: str) -> list[float]:
    return [float(ns) / 1e9 for ns in re.findall(r"^BenchmarkGeneration\S*\s+1\s+([\d.]+) ns/op", stdout, re.M)]


def jmh(output: Path, _: str) -> list[float]:
    [result] = json.loads(output.read_text())
    [samples] = result["primaryMetric"]["rawData"]
    return [ms / 1e3 for ms in samples]


def tinybench(output: Path, _: str) -> list[float]:
    return [ms / 1e3 for ms in json.loads(output.read_text())["samples_ms"]]


def pytest_benchmark(output: Path, _: str) -> list[float]:
    [result] = json.loads(output.read_text())["benchmarks"]
    assert result["stats"]["rounds"] == 1
    return [result["stats"]["mean"]]


BOTH = ("plain", "vectorizable")

LANGUAGES = [
    Language(
        "C++", "Google Benchmark", BOTH,
        ["build/tokens"],
        lambda output: ["build/bench", f"--benchmark_out={output}", "--benchmark_out_format=json"],
        google_benchmark, 10, IMPLEMENTATIONS / "cpp",
    ),
    Language(
        "Rust", "Criterion", BOTH,
        ["target/release/tokens"],
        lambda output: ["cargo", "bench", "--quiet", "--offline", "--bench", "generation"],
        criterion, 10, IMPLEMENTATIONS / "rust",
    ),
    Language(
        "Go", "testing", BOTH,
        ["build/tokens"],
        lambda output: ["build/bench", "-test.run=^$", "-test.bench=.", "-test.benchtime=1x", "-test.count=10"],
        go_testing, 10, IMPLEMENTATIONS / "go",
    ),
    Language(
        "Java", "JMH", BOTH,
        ["java", "-cp", JAVA_CLASSPATH, "langbench.Tokens"],
        lambda output: ["java", "-cp", JAVA_CLASSPATH, "org.openjdk.jmh.Main", "-rf", "json", "-rff", str(output)],
        jmh, 10, IMPLEMENTATIONS / "java",
    ),
    Language(
        "Node.js", "Tinybench", BOTH,
        ["node", "src/tokens.ts"],
        lambda output: ["node", "src/bench.ts"],
        tinybench, 10, IMPLEMENTATIONS / "node",
    ),
    Language(
        "Python", "pytest-benchmark", ("plain",),
        [".venv/bin/python", "tokens.py"],
        lambda output: [".venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--benchmark-json={output}"],
        pytest_benchmark, 1, IMPLEMENTATIONS / "python",
    ),
]
