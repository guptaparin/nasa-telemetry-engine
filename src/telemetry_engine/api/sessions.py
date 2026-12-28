"""Live replay sessions: one hybrid engine, one static baseline, one optional fault.

The reader drives the producer. A frame is computed only when the stream asks for the next one,
so a slow reader pauses the session and nothing is queued or dropped. A session ends, and frees
its slot, when its reader goes away, when the stream runs out, or after 60 seconds unread.
"""

import asyncio
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.data.channels import Access, ChannelData, label_table, load_channel
from telemetry_engine.data.scaling import SCALERS_PATH
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import ChannelProfile, Engine, build_profile
from telemetry_engine.eval.evaluate import TUNED_PATH, load_tuned, model_path
from telemetry_engine.faults.inject import HISTORY, SEVERITIES, Injector, Mode
from telemetry_engine.layers.predictor import WINDOW, OrtPredictor
from telemetry_engine.stream.ring import Ring
from telemetry_engine.types import Frame

MAX_SESSIONS = 4
IDLE_SECONDS = 60.0
REPLAY_AFTER = 400  # frames a stream must have shown before a replay can be injected
MAX_CATCH_UP = 0.1  # seconds of frames sent without a pause after the reader falls behind


class UnknownChannel(KeyError):
    pass


class UnknownSession(KeyError):
    pass


class TooManySessions(RuntimeError):
    pass


class Busy(RuntimeError):
    """The session already has a reader, or already has a fault running."""


class NotReady(RuntimeError):
    pass


class OutOfRange(ValueError):
    pass


class MissingArtifact(RuntimeError):
    """A committed model or config is absent; the message names the command that makes it."""


def settings() -> tuple[dict, str]:
    """The committed configurations and the served model."""
    for path, command in (
        (TUNED_PATH, "python -m telemetry_engine.eval.tune"),
        (SCALERS_PATH, "python -m telemetry_engine.data.scaling"),
    ):
        if not path.is_file():
            raise MissingArtifact(f"{path.name} is missing. Run: {command}")
    configs, served = load_tuned()
    if served is None:
        raise MissingArtifact(
            "no served model yet. Run: python -m telemetry_engine.eval.tune --serve"
        )
    return configs, served


def served_model(spacecraft: str, served: str):
    path = model_path(spacecraft, served)
    if not path.is_file():
        command = "python -m telemetry_engine.train.export"
        raise MissingArtifact(f"{path.name} is missing. Run: {command}")
    return path


@lru_cache(maxsize=8)
def _channel(chan_id: str, served: str) -> tuple[ChannelData, ChannelProfile]:
    data = load_channel(chan_id, Access.FINAL_EVAL)  # replay only; nothing is tuned from it
    return data, build_profile(chan_id, served_model(data.spacecraft, served))


@dataclass(eq=False)
class Session:
    id: str
    speed: float
    start: int
    idle_since: float
    data: ChannelData | None = None
    split: str = ""
    engine: Engine | None = None
    static: StaticBaseline | None = None
    injector: Injector | None = None
    history: Ring | None = None  # clean values shown so far
    position: int = 0  # the next frame
    produced: int = 0
    reading: bool = False


class SessionManager:
    def __init__(
        self,
        max_sessions: int = MAX_SESSIONS,
        idle_seconds: float = IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self._clock = clock
        self._sessions: dict[str, Session] = {}
        self._lock = threading.RLock()  # sessions are created on worker threads

    def __len__(self) -> int:
        return len(self._sessions)

    def _reap(self) -> None:
        now = self._clock()
        for session in list(self._sessions.values()):
            if not session.reading and now - session.idle_since > self.idle_seconds:
                del self._sessions[session.id]

    def _get(self, session_id: str) -> Session:
        with self._lock:
            self._reap()
            session = self._sessions.get(session_id)
        if session is None or session.engine is None:
            raise UnknownSession(session_id)
        return session

    def create(self, channel: str, start: int, speed: float) -> str:
        labels = label_table().get(channel)
        if labels is None:
            raise UnknownChannel(channel)
        if not 0 <= start < labels.test_length:
            raise OutOfRange(f"start must be between 0 and {labels.test_length - 1}")
        session = Session(secrets.token_urlsafe(12), speed, start, self._clock(), position=start)
        with self._lock:  # take the slot before the slow part
            self._reap()
            if len(self._sessions) >= self.max_sessions:
                raise TooManySessions(f"at most {self.max_sessions} sessions")
            self._sessions[session.id] = session
        try:
            self._build(session, channel)
        except BaseException:
            self.close(session.id)
            raise
        session.idle_since = self._clock()
        return session.id

    def _build(self, session: Session, channel: str) -> None:
        configs, served = settings()
        data, profile = _channel(channel, served)
        predictor = OrtPredictor(served_model(data.spacecraft, served))
        session.data = data
        session.split = "dev" if channel in load_split().dev else "test"
        session.static = StaticBaseline(profile, configs["static"].margins["static"])
        session.history = Ring(HISTORY, dtype=np.float64)
        session.engine = Engine(profile, configs[f"hybrid_{served}"], predictor)

    def close(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def produced(self, session_id: str) -> int:
        return self._get(session_id).produced

    def inject(self, session_id: str, mode: Mode, severity: float) -> int:
        """Start a fault at the next frame and return that frame's number."""
        session = self._get(session_id)
        if severity not in SEVERITIES[mode]:
            raise OutOfRange(f"{mode.value} severity must be one of {SEVERITIES[mode]}")
        if session.injector is not None:
            raise Busy("a fault is already running")
        if mode is Mode.REPLAY and len(session.history) < REPLAY_AFTER:
            raise NotReady(f"replay needs {REPLAY_AFTER} frames of history")
        if mode is Mode.FROZEN and not len(session.history):
            raise NotReady("a frozen sensor needs a frame to hold")
        session.injector = Injector(
            mode,
            severity,
            session.engine.profile.scaler.scale,
            session.static.limits,
            np.random.default_rng(),
        )
        return session.position

    def events(self, session_id: str) -> AsyncIterator[dict]:
        """Claim the session's one reader. Closing the iterator closes the session."""
        with self._lock:
            session = self._get(session_id)
            if session.reading:
                raise Busy("this session already has a reader")
            session.reading = True
        return self._stream(session)

    async def _stream(self, session: Session) -> AsyncIterator[dict]:
        try:
            yield {"event": "status", "data": self._status(session)}
            loop = asyncio.get_running_loop()
            due = loop.time()
            alarmed = {"hybrid": False, "static": False}
            while session.position < len(session.data.test):
                await asyncio.sleep(max(due - loop.time(), 0))
                frame, verdicts = self._step(session)
                yield {"event": "frame", "data": frame}
                for system, verdict in verdicts.items():
                    if verdict.alarm and not alarmed[system]:
                        yield {
                            "event": "alert",
                            "data": {
                                "seq": verdict.seq,
                                "system": system,
                                "reasons": verdict.reasons,
                                "scores": verdict.scores,
                                "fused": verdict.fused,
                            },
                        }
                    alarmed[system] = verdict.alarm
                # an absolute schedule, so coarse timers average out to the requested speed
                due = max(due + 1 / session.speed, loop.time() - MAX_CATCH_UP)
            yield {"event": "end", "data": {"seq": session.position, "reason": "end_of_stream"}}
        finally:
            self.close(session.id)

    def _status(self, session: Session) -> dict:
        return {
            "session_id": session.id,
            "channel": session.data.chan_id,
            "spacecraft": session.data.spacecraft,
            "split": session.split,
            "start": session.start,
            "speed": session.speed,
            "length": len(session.data.test),
            "warmup": WINDOW,
            "replay_after": REPLAY_AFTER,
        }

    def _step(self, session: Session) -> tuple[dict, dict]:
        data, t = session.data, session.position
        clean, cmd = float(data.test[t]), data.test_cmd[t]
        value, fault, injector = clean, None, session.injector
        if injector is not None:
            fault = {"mode": injector.mode.value, "severity": injector.severity,
                     "frame": injector.frame}
            value = injector.apply(clean, session.history)
            if injector.done:
                session.injector = None
        session.history.push(clean)

        frame = Frame(t, value, cmd)
        started = time.perf_counter()
        hybrid = session.engine.step(frame)
        step_ms = 1000 * (time.perf_counter() - started)
        static = session.static.step(frame)
        session.position += 1
        session.produced += 1
        band = hybrid.band or (None, None)
        return {
            "seq": t,
            "value": value,
            "clean": clean,
            "prediction": hybrid.pred,
            "band_low": band[0],
            "band_high": band[1],
            "commands": np.flatnonzero(cmd > 0.5).tolist(),
            "scores": hybrid.scores,
            "reasons": hybrid.reasons,
            "alarm": hybrid.alarm,
            "static_alarm": static.alarm,
            "label": any(e.start <= t <= e.end for e in data.events),
            "fault": fault,
            "step_ms": step_ms,
        }, {"hybrid": hybrid, "static": static}
