"""Checks every implementation against the answer keys. Nothing is timed until this passes."""

import json
import sys

import answers
from languages import DETECTION, LANGUAGES, ROOT, ROUNDS, WORKLOADS, Language, Workload, execute

SCRATCH = ROOT / "results/raw/verify"


def record_detections() -> None:
    [cpp] = [language for language in LANGUAGES if language.name == "C++"]
    trace = execute(cpp, DETECTION, 0, SCRATCH / "answers")
    answers.DETECTIONS.write_text(json.dumps([recorded["output"] for recorded in trace["rounds"][:ROUNDS]]))


def check(workload: Workload, language: Language) -> tuple[bool, str]:
    label = f"  {workload.name:<11} {language.name:<8}"
    try:
        rounds = execute(language, workload, 0, SCRATCH / f"{language.name}-{workload.name}")["rounds"]
    except RuntimeError as error:
        return False, f"{label} ERROR {error}"
    problem = answers.mismatch(workload, rounds, answers.load(workload))
    if problem is None and len(rounds) < ROUNDS:
        problem = f"only {len(rounds)} rounds"
    items = ROUNDS * workload.items_per_round
    return problem is None, f"{label} FAIL {problem}" if problem else f"{label} ok   {items} {workload.item}s match"


def main() -> int:
    record_detections()
    failures = 0
    # One at a time: programs that share the GPU slow each other down by more than the overlap saves.
    for workload in WORKLOADS:
        for language in LANGUAGES:
            passed, line = check(workload, language)
            print(line, flush=True)
            failures += not passed
    print("\nall implementations match" if failures == 0 else f"\n{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
