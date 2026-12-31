import json
import os
import re
from dataclasses import asdict
from pathlib import Path

from detection import PhotoDetector
from generation import TextGenerator

ROUNDS = 10
WORKLOADS = {"detection": PhotoDetector, "generation": TextGenerator}


def test_round(benchmark):
    workload = WORKLOADS[os.environ["LANG_BENCH_WORKLOAD"]](os.environ["LANG_BENCH_MODEL"], os.environ["LANG_BENCH_INPUT"])
    rounds = []

    def next_round():
        rounds.append(workload.run_round(len(rounds) % ROUNDS))

    for _ in range(int(os.environ["LANG_BENCH_WARMUP"])):
        next_round()
    benchmark.pedantic(next_round, rounds=ROUNDS, iterations=1)

    peak = re.search(r"VmHWM:\s+(\d+)", Path("/proc/self/status").read_text())
    trace = {"peak_memory_kb": int(peak[1]), "rounds": [asdict(r) for r in rounds]}
    Path(os.environ["LANG_BENCH_TRACE"]).write_text(json.dumps(trace))
