import json
import os
import re
from pathlib import Path

from model import Model

STEPS = 256
WARMUP_STEPS = 10


def test_generation(benchmark):
    """One timed generation after a short warmup, because pure Python is far slower than the rest."""
    model = Model(os.environ["LANG_BENCH_MODEL"])
    generations = [model.generate(WARMUP_STEPS)]
    benchmark.pedantic(lambda: generations.append(model.generate(STEPS)), rounds=1, iterations=1)

    peak = re.search(r"VmHWM:\s+(\d+)", Path("/proc/self/status").read_text())
    trace = {
        "peak_memory_kb": int(peak[1]),
        "tokens": generations[-1].tokens,
        "token_ns": [generation.token_ns for generation in generations],
    }
    Path(os.environ["LANG_BENCH_TRACE"]).write_text(json.dumps(trace))
