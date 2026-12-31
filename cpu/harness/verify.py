"""Checks every implementation against the C reference. Nothing is timed until this passes.

Tokens must match exactly. Final logits may differ slightly, because languages round differently
(fused multiply-add, 64-bit exp), but only within LOGIT_TOLERANCE.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from languages import LANGUAGES, MODELS, ROOT, Language

STEPS = 256
LOGIT_TOLERANCE = 0.01
CHECKED_MODELS = [MODELS / "stories260K.bin", MODELS / "stories15M.bin"]


def run(command: list[str], directory=ROOT) -> tuple[list[int], list[float]]:
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-600:])
    tokens, logits = result.stdout.strip().split("\n")
    return [int(t) for t in tokens.split()], [float(v) for v in logits.split()]


def check(language: Language, kernel: str, model: Path, expected: tuple[list[int], list[float]]) -> tuple[bool, str]:
    label = f"  {model.stem:<12} {language.name:<8} {kernel:<13}"
    expected_tokens, expected_logits = expected
    try:
        tokens, logits = run([*language.tokens, str(model), kernel, str(STEPS)], language.directory)
    except (RuntimeError, ValueError) as error:
        return False, f"{label} ERROR {error}"
    matching = next((i for i, (a, b) in enumerate(zip(tokens, expected_tokens)) if a != b), len(tokens))
    drift = max(abs(a - b) for a, b in zip(logits, expected_logits, strict=True))
    passed = tokens == expected_tokens and drift <= LOGIT_TOLERANCE
    return passed, f"{label} {'ok  ' if passed else 'FAIL'} {matching}/{STEPS} tokens, max logit drift {drift:.1e}"


def main() -> int:
    reference = str(ROOT / "reference/build/reference")
    expected = {model: run([reference, str(model), str(STEPS)]) for model in CHECKED_MODELS}
    assert all(len(tokens) == STEPS for tokens, _ in expected.values())

    # Correctness does not depend on speed, so unlike the benchmark this runs everything at once.
    jobs = [(language, kernel, model) for model in CHECKED_MODELS for language in LANGUAGES for kernel in language.kernels]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        results = list(pool.map(lambda job: check(*job, expected[job[2]]), jobs))

    for _, line in results:
        print(line)
    failures = sum(not passed for passed, _ in results)
    print("\nall implementations match the reference" if failures == 0 else f"\n{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
