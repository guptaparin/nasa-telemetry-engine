"""L2 statistical baseline (design §5.3): a slow level tracker and a rolling robust z."""

import numpy as np

from telemetry_engine.data.scaling import FLOOR, Scaler
from telemetry_engine.stream.ring import Ring

WINDOW = 256
MIN_HISTORY = 64  # fewer samples give no usable median and MAD


class Statistical:
    def __init__(self, scaler: Scaler, ewma: float, level_limit: float, roll_limit: float):
        self._center = scaler.center
        self._scale = scaler.scale
        self._alpha = ewma
        self._level_limit = level_limit
        self._roll_limit = roll_limit
        self._level = scaler.center
        self._window = Ring(WINDOW, dtype=np.float64)

    def update(self, x: float) -> float:
        self._level += self._alpha * (x - self._level)
        score = abs(self._level - self._center) / self._scale / self._level_limit
        past = self._window.last(WINDOW)[:, 0]
        if len(past) >= MIN_HISTORY:
            median = np.median(past)
            spread = max(1.4826 * float(np.median(np.abs(past - median))), FLOOR)
            score = max(score, abs(x - float(median)) / spread / self._roll_limit)
        self._window.push(x)
        return float(score)

    @property
    def nbytes(self) -> int:
        return self._window.nbytes
