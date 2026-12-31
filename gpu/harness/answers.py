"""The answer keys, and how closely an implementation has to match them.

Text: token ids recorded by prepare/prompts.cpp, using llama.cpp's own sampler. They must match exactly.
Photos: what the C++ version finds. The same objects with the same labels in the same order, and boxes that may
differ only by the rounding of 32-bit numbers.
"""

import json

from languages import DATA, DETECTION, ROUNDS, Workload

DETECTIONS = DATA / "expected_detections.json"
TOKENS = DATA / "expected_tokens.txt"
MAX_BOX_DRIFT = 0.01  # pixels
MAX_SCORE_DRIFT = 0.0001


def load(workload: Workload) -> list[list]:
    """One entry per round."""
    if workload is DETECTION:
        return json.loads(DETECTIONS.read_text())
    return [[int(token) for token in line.split()] for line in TOKENS.read_text().splitlines()]


def mismatch(workload: Workload, rounds: list[dict], expected: list[list]) -> str | None:
    """Describes the first difference, or returns None if every round matches."""
    for index, recorded in enumerate(rounds):
        output, answer = recorded["output"], expected[index % ROUNDS]
        if len(output) != len(answer):
            return f"round {index}: {len(output)} {workload.item}s instead of {len(answer)}"
        for position, (got, want) in enumerate(zip(output, answer)):
            if not (same_objects(got, want) if workload is DETECTION else got == want):
                return f"round {index}, {workload.item} {position}: got {got}, expected {want}"
    return None


def same_objects(got: list[list[float]], want: list[list[float]]) -> bool:
    return len(got) == len(want) and all(
        a[5] == b[5]
        and abs(a[4] - b[4]) <= MAX_SCORE_DRIFT
        and all(abs(p - q) <= MAX_BOX_DRIFT for p, q in zip(a[:4], b[:4]))
        for a, b in zip(got, want)
    )
