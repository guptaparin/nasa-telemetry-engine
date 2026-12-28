"""The comparison system: static limits from train, and nothing else (design §6)."""

import numpy as np

from telemetry_engine.engine import ChannelProfile, Intake
from telemetry_engine.types import Frame, Verdict


class StaticBaseline:
    def __init__(self, profile: ChannelProfile, margin: float):
        self._lo, self._hi = profile.guards.lo, profile.guards.hi
        # strictly past train min/max widened by margin x scale, as in the L1 bounds guard
        self._limit = float(np.nextafter(margin * profile.scaler.scale, np.inf))
        self._intake = Intake(profile.scaler.center, profile.guards.n_cmd)

    def step(self, frame: Frame) -> Verdict:
        checked = self._intake.check(frame)
        x = checked.frame.value
        score = max(self._lo - x, x - self._hi, 0.0) / self._limit
        reasons = list(checked.faults) + (["static"] if score >= 1 else [])
        fused = max(score, 1.0) if checked.faults else score
        return Verdict(
            frame.seq, fused, bool(reasons), {"static": score}, reasons, pred=None, band=None
        )
