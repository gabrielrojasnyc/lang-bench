"""Watches the GPU with nvidia-smi while a benchmark runs."""

import subprocess
import threading
from datetime import datetime

SLOW_CORES = ("taskset", "-c", "0-4")  # Cortex-A725, away from the benchmark
FIELDS = "timestamp,utilization.gpu,power.draw,clocks.sm,temperature.gpu"
SAMPLE_MS = 100


def query(*arguments: str) -> list[list[str]]:
    command = [*SLOW_CORES, "nvidia-smi", *arguments, "--format=csv,noheader,nounits"]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return [line.split(", ") for line in output.splitlines()]


def processes() -> dict[int, int]:
    """Megabytes used by each process on the GPU."""
    return {int(pid): int(memory) for pid, memory in query("--query-compute-apps=pid,used_memory")}


class Monitor:
    """Use as a context manager around the benchmark, then ask about a window of time inside it."""

    def __enter__(self) -> "Monitor":
        command = [*SLOW_CORES, "nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits", f"-lms={SAMPLE_MS}"]
        self._sampler = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        self._finished = threading.Event()
        self._peak_memory_mb = 0
        self._memory = threading.Thread(target=self._watch_memory)
        self._memory.start()
        return self

    def __exit__(self, *_) -> None:
        self._finished.set()
        self._memory.join()
        self._sampler.terminate()
        self._lines = self._sampler.communicate()[0].splitlines()

    def _watch_memory(self) -> None:
        while not self._finished.wait(1):
            self._peak_memory_mb = max(self._peak_memory_mb, sum(processes().values()))

    def summary(self, start_ms: int, end_ms: int) -> dict:
        samples = []
        for line in self._lines:
            timestamp, *values = line.split(", ")
            at_ms = datetime.strptime(timestamp, "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1000
            if start_ms <= at_ms <= end_ms and len(values) == 4:
                samples.append([float(value) for value in values])
        if len(samples) < 5:
            raise RuntimeError(f"only {len(samples)} GPU samples in the timed window")
        busy, watts, clock, temperature = (sum(column) / len(samples) for column in zip(*samples))
        return {
            "busy_percent": busy, "watts": watts, "clock_mhz": clock, "temperature_c": temperature,
            "memory_mb": self._peak_memory_mb, "samples": len(samples),
        }
