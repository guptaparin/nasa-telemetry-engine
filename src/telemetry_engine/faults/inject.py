"""The five faults of design §6, applied one frame at a time to the telemetry only.

The live API and the campaign share this class. Commands are never touched.

    drift         linear ramp to k x scale, up or down
    frozen        holds the last value
    replay        an earlier window, 200 or more frames back, plus noise of sigma x scale
    stealth bias  constant k x scale up or down, clipped to the static baseline's limits
    noise burst   Gaussian noise of k x scale, plus 5 impulses of 3k x scale
"""

from enum import Enum

import numpy as np

from telemetry_engine.stream.ring import Ring

DURATION = 200
MIN_REPLAY_LAG = 200
HISTORY = 2048  # clean frames an attacker can replay from
IMPULSES = 5
CHANGED = 0.1  # in scale units
MIN_CHANGED_SHARE = 0.05
SEED = 20261228


class Mode(Enum):
    DRIFT = "drift"
    FROZEN = "frozen"
    REPLAY = "replay"
    STEALTH_BIAS = "stealth_bias"
    NOISE_BURST = "noise_burst"


SEVERITIES: dict[Mode, list[float]] = {
    Mode.DRIFT: [2.0, 5.0, 10.0],  # k
    Mode.FROZEN: [1.0],  # one level; the number is not used
    Mode.REPLAY: [0.0, 0.05, 0.2],  # noise sigma
    Mode.STEALTH_BIAS: [0.5, 1.0, 2.0],  # k
    Mode.NOISE_BURST: [1.0, 3.0, 6.0],  # k
}


class Injector:
    def __init__(
        self,
        mode: Mode,
        severity: float,
        scale: float,
        static_limits: tuple[float, float],
        rng: np.random.Generator,
        duration: int = DURATION,
    ):
        self.mode = mode
        self.severity = severity
        self.duration = duration
        self.frame = 0  # fault frames applied so far
        self._scale = scale
        self._lo, self._hi = static_limits
        self._rng = rng
        self._sign = float(rng.choice((-1.0, 1.0)))
        self._window: np.ndarray | None = None  # replayed values, taken at onset

    @property
    def done(self) -> bool:
        return self.frame >= self.duration

    def apply(self, x: float, history: Ring) -> float:
        """The value the attacker shows instead of x. history holds the clean values before x."""
        if self.done:
            return x
        if self.frame == 0:
            self._start(history)
        i = self.frame
        self.frame += 1
        k, scale = self.severity, self._scale
        if self.mode is Mode.DRIFT:
            return x + self._sign * k * scale * (i + 1) / self.duration
        if self.mode is Mode.FROZEN:
            return float(self._window[0])
        if self.mode is Mode.REPLAY:
            return float(self._window[i]) + k * scale * float(self._rng.standard_normal())
        if self.mode is Mode.STEALTH_BIAS:
            return float(np.clip(x + self._sign * k * scale, self._lo, self._hi))
        spike = 3 * k * scale * self._impulses.get(i, 0.0)
        return x + k * scale * float(self._rng.standard_normal()) + spike

    def _start(self, history: Ring) -> None:
        """Take what the fault needs from the past; nothing here grows with the stream."""
        past = history.last(history.capacity)[:, 0]
        if self.mode is Mode.FROZEN:
            if not len(past):
                raise ValueError("a frozen sensor needs history")
            self._window = past[-1:].copy()
        elif self.mode is Mode.REPLAY:
            shortest = max(MIN_REPLAY_LAG, self.duration)  # the source ends before the onset
            if len(past) < shortest:
                raise ValueError(f"replay needs {shortest} frames of history, got {len(past)}")
            lag = int(self._rng.integers(shortest, len(past) + 1))
            start = len(past) - lag
            self._window = past[start : start + self.duration].copy()
        elif self.mode is Mode.NOISE_BURST:
            count = min(IMPULSES, self.duration)
            at = self._rng.choice(self.duration, count, replace=False)
            signs = self._rng.choice((-1.0, 1.0), count)
            self._impulses = dict(zip(at.tolist(), signs.tolist(), strict=True))


def inject_array(
    xs: np.ndarray,
    onset: int,
    mode: Mode,
    severity: float | None = None,
    *,
    scale: float = 1.0,
    static_limits: tuple[float, float] = (-np.inf, np.inf),
    seed: int | list[int] = SEED,
    duration: int = DURATION,
) -> np.ndarray:
    """A copy of xs with one fault starting at onset. severity defaults to the middle level."""
    levels = SEVERITIES[mode]
    injector = Injector(
        mode,
        levels[len(levels) // 2] if severity is None else severity,
        scale,
        static_limits,
        np.random.default_rng(seed),
        duration,
    )
    out = np.array(xs, dtype=np.float64)
    history = Ring(HISTORY, dtype=np.float64)
    for x in out[max(onset - HISTORY, 0) : onset]:
        history.push(x)
    for t in range(onset, min(onset + duration, len(out))):
        clean = out[t]
        out[t] = injector.apply(float(clean), history)
        history.push(clean)
    return out


def is_noop(clean: np.ndarray, injected: np.ndarray, scale: float) -> bool:
    """Whether the fault barely changed its own frames; both arguments are the fault window."""
    changed = np.abs(np.asarray(injected) - np.asarray(clean)) > CHANGED * scale
    return bool(changed.mean() < MIN_CHANGED_SHARE)
