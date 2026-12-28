"""Core value types shared by the engine, evaluation and API."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    """A run of frames, inclusive at both ends."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def overlaps(self, other: "Interval") -> bool:
        return self.start <= other.end and other.start <= self.end


@dataclass(frozen=True, eq=False)
class Frame:
    seq: int
    value: float
    cmd: np.ndarray


@dataclass(frozen=True)
class Verdict:
    seq: int
    fused: float
    alarm: bool
    scores: dict[str, float]
    reasons: list[str]
    pred: float | None
    band: tuple[float, float] | None
