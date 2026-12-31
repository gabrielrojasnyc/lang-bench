import time
from dataclasses import dataclass, field


@dataclass
class Round:
    """One entry per photo or token."""

    started_at_ms: int = field(default_factory=lambda: time.time_ns() // 1_000_000)
    item_ns: list[int] = field(default_factory=list)
    engine_ns: list[int] = field(default_factory=list)
    output: list = field(default_factory=list)
