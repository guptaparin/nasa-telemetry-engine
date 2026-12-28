"""One frame in, one verdict out, in fixed memory (design §5).

Every layer scores 1.0 at its alarm limit and the fused score is the maximum, so the reason
for each alarm is known. Nothing looks past the current frame.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, load_channel
from telemetry_engine.data.scaling import Scaler, load_scalers
from telemetry_engine.layers.guards import GuardProfile, Guards, fit_guards
from telemetry_engine.layers.predictor import WINDOW, last_value_series, predict_series
from telemetry_engine.layers.replay import ReplayGuard
from telemetry_engine.layers.statistical import Statistical
from telemetry_engine.layers.threshold import DynamicThreshold
from telemetry_engine.stream.ring import Ring
from telemetry_engine.types import Frame, Verdict

MAX_GAP = 128  # missing frames; a longer gap restarts warm-up
SEED_FRACTION = 0.2  # the last part of train, whose errors seed the threshold history


class Predictor(Protocol):
    def predict(self, values: np.ndarray, cmds: np.ndarray) -> float: ...


@dataclass(frozen=True, eq=False)
class ChannelProfile:
    """Everything learned from a channel's train stream."""

    chan_id: str
    spacecraft: str
    scaler: Scaler
    guards: GuardProfile
    seed_errors: np.ndarray


def build_profile(chan_id: str, model_path: Path | None) -> ChannelProfile:
    """Everything the engine needs for one channel, from its train stream only.

    model_path is the forecaster whose errors seed the threshold; None means last-value.
    """
    chan = load_channel(chan_id, Access.TRAIN)
    scaler = load_scalers()[chan_id]
    values = scaler.transform(chan.train).astype(np.float32)
    if model_path is None:
        preds = last_value_series(values)
    else:
        preds = predict_series(model_path, values, chan.train_cmd)
    start = max(int(len(values) * (1 - SEED_FRACTION)), WINDOW)
    return ChannelProfile(
        chan_id=chan_id,
        spacecraft=chan.spacecraft,
        scaler=scaler,
        guards=fit_guards(chan.train, chan.train_cmd, scaler),
        seed_errors=np.abs(values[start:] - preds[start:]),
    )


@dataclass(frozen=True, eq=False)
class Checked:
    frame: Frame  # safe to use: bad numbers replaced by the last good ones
    faults: list[str]  # invalid_value, sequence_gap
    restart: bool


class Intake:
    """Bad input handling, shared by the engine and the static baseline."""

    def __init__(self, fallback: float, n_cmd: int):
        self._value = fallback
        self._cmd = np.zeros(n_cmd)  # last good command row
        self._seq: int | None = None

    def check(self, frame: Frame) -> Checked:
        faults, restart = [], False
        if self._seq is not None and frame.seq != self._seq + 1:
            faults.append("sequence_gap")
            missing = frame.seq - self._seq - 1
            restart = missing > MAX_GAP or missing < 0  # going backwards is never short
        self._seq = frame.seq

        value, cmd = frame.value, frame.cmd
        bad_cmd = ~np.isfinite(cmd)
        if not np.isfinite(value) or bad_cmd.any():
            faults.append("invalid_value")
        if np.isfinite(value):
            self._value = value
        if bad_cmd.any():
            cmd = np.where(bad_cmd, self._cmd, cmd)
        self._cmd[:] = cmd
        return Checked(Frame(frame.seq, self._value, cmd), faults, restart)

    @property
    def nbytes(self) -> int:
        return self._cmd.nbytes


class Engine:
    def __init__(self, chan: ChannelProfile, config: EngineConfig, predictor: Predictor | None):
        if "l3" in config.layers and predictor is None:
            raise ValueError("the forecaster layer needs a predictor")
        self.profile = chan
        self.config = config
        self.predictor = predictor
        self._intake = Intake(chan.scaler.center, chan.guards.n_cmd)
        self._over = 0  # consecutive frames at or over the limit
        self._build_layers()

    def _build_layers(self) -> None:
        chan, config = self.profile, self.config
        self._guards = self._replay = self._statistical = self._threshold = None
        if "l1" in config.layers:
            self._guards = Guards(chan.guards, chan.scaler, config.margins)
            margin = config.margins.get("replay")
            eligible = margin is not None and chan.guards.eligible.get("replay", False)
            self._replay = ReplayGuard(
                chan.guards.natural_replay_run, chan.scaler.scale, margin or 1.0, eligible
            )
        if "l2" in config.layers:
            self._statistical = Statistical(chan.scaler, **config.l2)
        if "l3" in config.layers:
            self._threshold = DynamicThreshold(**config.l3, seed_errors=chan.seed_errors)
            self._values = Ring(WINDOW)  # scaled values before the current frame
            self._cmds = Ring(WINDOW, width=chan.guards.n_cmd)  # up to the current frame

    @property
    def replay_history(self) -> Ring | None:
        return None if self._replay is None else self._replay.history

    def step(self, frame: Frame) -> Verdict:
        checked = self._intake.check(frame)
        if checked.restart:
            self._build_layers()
            self._over = 0

        scores: dict[str, float] = {}
        reasons = list(checked.faults)
        if self._guards is not None:
            guards = self._guards.update(checked.frame)
            guards["replay"] = self._replay.update(checked.frame.value)
            scores["l1"] = max(guards.values())
            reasons += [name for name, score in guards.items() if score >= 1]
        if self._statistical is not None:
            scores["l2"] = self._statistical.update(checked.frame.value)
            if scores["l2"] >= 1:
                reasons.append("statistical")
        pred = band = None
        if self._threshold is not None:
            scores["l3"], pred, band = self._forecast(checked.frame)
            if scores["l3"] >= 1:
                reasons.append("forecast")

        fused = max(scores.values(), default=0.0)
        self._over = self._over + 1 if fused >= 1 else 0
        alarm = self._over >= self.config.debounce
        if checked.faults:  # bad input skips the debounce
            fused, alarm = max(fused, 1.0), True
        return Verdict(frame.seq, fused, alarm, scores, reasons, pred=pred, band=band)

    def _forecast(self, frame: Frame) -> tuple[float, float | None, tuple[float, float] | None]:
        """L3 score, and the prediction and band in raw units. Silent for the first 128."""
        center, scale = self.profile.scaler.center, self.profile.scaler.scale
        value = np.float32((frame.value - center) / scale)
        self._cmds.push(frame.cmd)
        out = (0.0, None, None)
        if len(self._values) == WINDOW:
            pred = self.predictor.predict(self._values.last(WINDOW)[:, 0], self._cmds.last(WINDOW))
            score = self._threshold.update(abs(float(value) - pred))
            eps = self._threshold.epsilon
            band = (center + (pred - eps) * scale, center + (pred + eps) * scale)
            out = (score, center + pred * scale, band)
        self._values.push(value)
        return out

    @property
    def state_bytes(self) -> int:
        parts = (self._intake, self._guards, self._replay, self._statistical)
        total = sum(part.nbytes for part in parts if part is not None)
        if self._threshold is not None:
            total += self._threshold.nbytes + self._values.nbytes + self._cmds.nbytes
        return total
