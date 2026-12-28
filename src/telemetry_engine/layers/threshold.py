"""Causal nonparametric dynamic threshold on forecast errors (design §5.5).

The score of a frame is its smoothed error over a limit computed from earlier frames only.
Errors above the limit never enter the history, so an ongoing anomaly cannot raise it. The
price: after a permanent shift in the error level, the alarm stays on until a restart.
"""

import numpy as np

from telemetry_engine.stream.ring import Ring

Z_MAX = 12.0
Z_STEP = 0.5
EVERY = 8  # frames between recomputations of the limit
_TINY = 1e-12  # a spread this small is rounding noise


class DynamicThreshold:
    def __init__(
        self,
        alpha: float,
        history: int,
        z_floor: float,
        eps_min: float,
        seed_errors: np.ndarray,
    ):
        self._alpha = alpha
        self._z_floor = z_floor
        self._zs = np.arange(z_floor, Z_MAX + Z_STEP / 2, Z_STEP)
        self._eps_min = eps_min
        self._history = Ring(history, dtype=np.float64)
        self._smoothed: float | None = None
        for error in np.asarray(seed_errors, dtype=np.float64):
            self._history.push(self._smooth(float(error)))
        self._tick = 0
        self.epsilon = float(eps_min)

    def _smooth(self, error: float) -> float:
        previous = error if self._smoothed is None else self._smoothed
        self._smoothed = previous + self._alpha * (error - previous)
        return self._smoothed

    def update(self, error: float) -> float:
        if self._tick % EVERY == 0:
            self.epsilon = max(self._limit(), self._eps_min)
        self._tick += 1
        smoothed = self._smooth(float(error))
        if smoothed <= self.epsilon:
            self._history.push(smoothed)
        return smoothed / self.epsilon

    def _limit(self) -> float:
        """mean + z * std for the z that best separates the errors above it (Telemanom)."""
        h = self._history.last(self._history.capacity)[:, 0]
        if not len(h):
            return 0.0
        mean, std = float(h.mean()), float(h.std())
        floor = mean + self._z_floor * std
        if std <= _TINY:
            return floor
        eps = mean + self._zs * std
        eps = eps[eps < h.max()]  # higher candidates have nothing above them
        if not len(eps):
            return floor
        above = h > eps[:, None]
        n_above = above.sum(axis=1)
        sequences = above[:, 0] + (above[:, 1:] & ~above[:, :-1]).sum(axis=1)
        below = ~above
        n_below = len(h) - n_above
        usable = (n_above > 0) & (n_below > 0)
        if not usable.any():
            return floor
        count = np.maximum(n_below, 1)
        mean_below = (below @ h) / count
        var_below = (below * (h - mean_below[:, None]) ** 2).sum(axis=1) / count
        gain = (mean - mean_below) / mean + (std - np.sqrt(var_below)) / std
        value = np.where(usable, gain / np.maximum(n_above + sequences**2, 1), -np.inf)
        return float(eps[int(value.argmax())])

    @property
    def nbytes(self) -> int:
        return self._history.nbytes
