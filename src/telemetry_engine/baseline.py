"""The comparison system: static limits from train, and nothing else (design §6)."""

import numpy as np

from telemetry_engine.engine import ChannelProfile, Intake
from telemetry_engine.types import Frame, Verdict


class StaticBaseline:
    def __init__(self, profile: ChannelProfile, margin: float):
        self._lo, self._hi = profile.guards.lo, profile.guards.hi
        self._width = margin * profile.scaler.scale
        # strictly past train min/max widened by margin x scale, as in the L1 bounds guard
        self._limit = float(np.nextafter(self._width, np.inf))
        self._intake = Intake(profile.scaler.center, profile.guards.n_cmd)

    @property
    def limits(self) -> tuple[float, float]:
        """The lowest and highest values that raise no alarm."""
        lo, hi = self._lo - self._width, self._hi + self._width
        # adding and subtracting again can round one step past the width
        while self._lo - lo > self._width:
            lo = float(np.nextafter(lo, np.inf))
        while hi - self._hi > self._width:
            hi = float(np.nextafter(hi, -np.inf))
        return lo, hi

    def step(self, frame: Frame) -> Verdict:
        checked = self._intake.check(frame)
        x = checked.frame.value
        score = max(self._lo - x, x - self._hi, 0.0) / self._limit
        reasons = list(checked.faults) + (["static"] if score >= 1 else [])
        fused = max(score, 1.0) if checked.faults else score
        return Verdict(
            frame.seq, fused, bool(reasons), {"static": score}, reasons, pred=None, band=None
        )
