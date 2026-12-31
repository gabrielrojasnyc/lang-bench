import time
from pathlib import Path

import numpy as np

from engines import Generator
from rounds import Round

STEPS = 256
MAX_TOKENS = 512


class TextGenerator:
    """Continues prompts, always choosing the token with the highest score."""

    def __init__(self, model_path: str, prompts_path: str):
        self._engine = Generator(model_path, MAX_TOKENS)
        self._prompts = [np.array(line.split(), np.int32) for line in Path(prompts_path).read_text().splitlines()]
        self._scores = np.empty(self._engine.vocabulary, np.float32)

    def run_round(self, round_index: int) -> Round:
        """Generates 256 tokens for one prompt and times each token. The first includes reading the prompt."""
        result = Round()
        token = 0
        for step in range(STEPS):
            start = time.perf_counter_ns()
            if step == 0:
                engine_ns = self._engine.prompt(self._prompts[round_index], self._scores)
            else:
                engine_ns = self._engine.next(token, self._scores)
            token = int(self._scores.argmax())
            result.item_ns.append(time.perf_counter_ns() - start)
            result.engine_ns.append(engine_ns)
            result.output.append(token)
        return result
