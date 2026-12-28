"""Near-duplicate replay detection (design §5.2).

For every lag from 64 to 2,047 frames, count the consecutive frames that repeat what was seen
that long ago. Blind spots: older windows, noise above the tolerance, repetitive or flat
channels (the guard abstains) and attackers who replay commands too.
"""

import numpy as np

from telemetry_engine.stream.ring import Ring

MIN_LAG = 64
MAX_LAG = 2047
TOLERANCE = 0.1  # in scale units
MIN_RUN = 64
MIN_CHANGES = 5


def longest_natural_run(train: np.ndarray, scale: float) -> int:
    """The longest near-duplicate run that train produces by itself, over all lags."""
    longest = 0
    for lag in range(MIN_LAG, min(MAX_LAG, len(train) - 1) + 1):
        match = np.abs(train[lag:] - train[:-lag]) <= TOLERANCE * scale
        breaks = np.flatnonzero(~np.r_[False, match, False])
        longest = max(longest, int(np.diff(breaks).max()) - 1)
    return longest


class ReplayGuard:
    def __init__(self, natural_run: int, scale: float, margin: float, eligible: bool):
        self.eligible = eligible
        self.lag: int | None = None
        self._tolerance = TOLERANCE * scale
        # a run must be strictly longer than margin x the natural run, and at least MIN_RUN
        self._limit = max(int(margin * natural_run) + 1, MIN_RUN)
        lags = MAX_LAG - MIN_LAG + 1
        self._history = Ring(MAX_LAG + 1, dtype=np.float64)
        self._run = np.zeros(lags, dtype=np.int32)
        self._changes = np.zeros(lags, dtype=np.int32)
        self._prev: float | None = None

    def update(self, x: float) -> float:
        if not self.eligible:
            return 0.0
        past = self._history.last(MAX_LAG)[:, 0]
        n = len(past) - MIN_LAG + 1  # lags that already have history
        stepped = self._prev is not None and abs(x - self._prev) > self._tolerance
        score = 0.0
        self.lag = None
        if n > 0:
            lagged = past[:n][::-1]  # lagged[i] is the value (MIN_LAG + i) frames ago
            match = np.abs(x - lagged) <= self._tolerance
            self._run[:n] = np.where(match, self._run[:n] + 1, 0)
            self._changes[:n] = np.where(match, self._changes[:n] + stepped, 0)
            counted = np.where(self._changes[:n] >= MIN_CHANGES, self._run[:n], 0)
            best = int(counted.argmax())
            score = float(counted[best]) / self._limit
            if score >= 1:
                self.lag = MIN_LAG + best
        self._history.push(x)
        self._prev = x
        return score

    @property
    def nbytes(self) -> int:
        return self._history.nbytes + self._run.nbytes + self._changes.nbytes
