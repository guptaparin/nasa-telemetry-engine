"""L1 deterministic guards (design §5.1). Every limit is learned from train.

Each score is observed / limit, so 1.0 is the alarm limit. A guard that train gives no basis
for, or that has no margin, scores 0.
"""

from dataclasses import dataclass, field

import numpy as np

from telemetry_engine.data.scaling import Scaler, is_flat
from telemetry_engine.layers.replay import longest_natural_run
from telemetry_engine.types import Frame

RESPONSE_WINDOW = 10  # frames a command has to move the value; also how long a miss is held
RESPONSE_DELTA = 0.5  # in scale units
MIN_ACTIVATIONS = 5
MIN_RESPONSE_RATE = 0.9
MISSES_TO_ALARM = 2


@dataclass(frozen=True)
class GuardProfile:
    lo: float
    hi: float
    max_step: float
    max_flat_run: int
    responsive_cmds: dict[int, float] = field(default_factory=dict)  # command -> response rate
    natural_replay_run: int = 0
    eligible: dict[str, bool] = field(default_factory=dict)
    n_cmd: int = 0  # command columns in the stream


def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True."""
    breaks = np.flatnonzero(~np.r_[False, mask, False])
    return int(np.diff(breaks).max()) - 1


def activations(column: np.ndarray) -> np.ndarray:
    """Frames where a command turns on and a full response window follows."""
    edges = np.flatnonzero((column[1:] > 0.5) & (column[:-1] <= 0.5)) + 1
    return edges[edges < len(column) - RESPONSE_WINDOW]


def _responsive(train: np.ndarray, cmd: np.ndarray, delta: float) -> dict[int, float]:
    found = {}
    for column in range(cmd.shape[1]):
        edges = activations(cmd[:, column])
        if len(edges) < MIN_ACTIVATIONS:
            continue
        answered = [
            np.abs(train[t + 1 : t + RESPONSE_WINDOW + 1] - train[t]).max() > delta for t in edges
        ]
        rate = float(np.mean(answered))
        if rate >= MIN_RESPONSE_RATE:
            found[column] = rate
    return found


def fit_guards(train: np.ndarray, train_cmd: np.ndarray, scaler: Scaler) -> GuardProfile:
    steps = np.abs(np.diff(train))
    max_step = float(steps.max())
    max_flat_run = _longest_run(steps == 0) + 1  # in frames, not steps
    responsive = _responsive(train, train_cmd, RESPONSE_DELTA * scaler.scale)
    natural_run = longest_natural_run(train, scaler.scale)
    return GuardProfile(
        lo=float(train.min()),
        hi=float(train.max()),
        max_step=max_step,
        max_flat_run=max_flat_run,
        responsive_cmds=responsive,
        natural_replay_run=natural_run,
        n_cmd=train_cmd.shape[1],
        eligible={
            "bounds": True,
            "flatline": not is_flat(train),
            "slew": max_step > 0,
            "command": bool(responsive),
            "replay": not is_flat(train) and natural_run < len(train) / 2,
        },
    )


def _above(limit: float) -> float:
    """The smallest number past a limit, so that reaching the limit is not yet an alarm."""
    return float(np.nextafter(limit, np.inf))


class Guards:
    def __init__(self, profile: GuardProfile, scaler: Scaler, margins: dict[str, float]):
        def margin(name: str) -> float | None:
            return margins.get(name) if profile.eligible.get(name) else None

        self.lo, self.hi = profile.lo, profile.hi
        m = margin("bounds")
        self._bounds_limit = None if m is None else _above(m * scaler.scale)
        m = margin("flatline")
        # a run must be strictly longer than margin x the longest train run
        self._flat_limit = None if m is None else int(m * profile.max_flat_run) + 1
        m = margin("slew")
        self._slew_limit = None if m is None else _above(m * profile.max_step)
        m = margin("command")
        self._miss_limit = None if m is None else m * MISSES_TO_ALARM

        columns = sorted(profile.responsive_cmds) if self._miss_limit is not None else []
        self._columns = np.array(columns, dtype=np.intp)
        self._delta = RESPONSE_DELTA * scaler.scale
        n = len(self._columns)
        self._was_on = np.ones(n, dtype=bool)  # no edge can be seen on the first frame
        self._pending = np.zeros((RESPONSE_WINDOW, n), dtype=bool)
        self._start = np.zeros(RESPONSE_WINDOW)  # value when the activation in this slot began
        self._misses = np.zeros(n, dtype=np.int64)
        self._tick = 0
        self._hold = 0
        self._held_score = 0.0
        self._prev: float | None = None
        self._run = 0

    def update(self, frame: Frame) -> dict[str, float]:
        x = frame.value
        scores = {"bounds": 0.0, "flatline": 0.0, "slew": 0.0, "command": 0.0}
        if self._bounds_limit is not None:
            scores["bounds"] = max(self.lo - x, x - self.hi, 0.0) / self._bounds_limit
        self._run = self._run + 1 if x == self._prev else 1
        if self._flat_limit is not None:
            scores["flatline"] = self._run / self._flat_limit
        if self._slew_limit is not None and self._prev is not None:
            scores["slew"] = abs(x - self._prev) / self._slew_limit
        if len(self._columns):
            scores["command"] = self._command(x, frame.cmd)
        self._prev = x
        return scores

    def _command(self, x: float, cmd: np.ndarray) -> float:
        slot = self._tick % RESPONSE_WINDOW
        moved = np.abs(x - self._start) > self._delta
        answered = (self._pending & moved[:, None]).any(axis=0)
        self._misses[answered] = 0
        self._pending[moved] = False
        silent = self._pending[slot]  # began RESPONSE_WINDOW frames ago and never moved
        if silent.any():
            self._misses[silent] += 1
            worst = float(self._misses[silent].max()) / self._miss_limit
            if worst >= 1:
                self._hold, self._held_score = RESPONSE_WINDOW, worst

        on = cmd[self._columns] > 0.5
        self._pending[slot] = on & ~self._was_on
        self._start[slot] = x
        self._was_on[:] = on
        self._tick += 1

        if self._hold:
            self._hold -= 1
            return self._held_score
        share = float(self._misses.max()) / self._miss_limit
        return share if share < 1 else 0.0  # an alarm lasts only as long as the hold

    @property
    def nbytes(self) -> int:
        arrays = (self._columns, self._was_on, self._pending, self._start, self._misses)
        return sum(a.nbytes for a in arrays)
