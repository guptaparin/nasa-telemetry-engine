import asyncio
import time

import pytest

from telemetry_engine.api import sessions
from telemetry_engine.api.sessions import (
    Busy,
    MissingArtifact,
    NotReady,
    OutOfRange,
    SessionManager,
    TooManySessions,
    UnknownChannel,
    UnknownSession,
)
from telemetry_engine.data.channels import label_table
from telemetry_engine.data.split import load_split
from telemetry_engine.faults.inject import Mode

CHANNEL = load_split().dev[0]
LENGTH = label_table()[CHANNEL].test_length
FAST = 1e9  # no pacing; the HTTP schema is what limits speed


def run(coroutine):
    return asyncio.run(coroutine)


async def take(stream, n, kind="frame"):
    """The data of the next n events of one kind."""
    found = []
    while len(found) < n:
        event = await anext(stream)
        if event["event"] == kind:
            found.append(event["data"])
    return found


@pytest.fixture
def manager():
    return SessionManager()


def test_stream_starts_with_status_and_sends_frames_in_order(manager):
    async def go():
        stream = manager.events(manager.create(CHANNEL, 100, FAST))
        status = await anext(stream)
        assert status["event"] == "status"
        assert status["data"]["channel"] == CHANNEL and status["data"]["split"] == "dev"
        assert status["data"]["length"] == LENGTH and status["data"]["warmup"] == 128
        frames = await take(stream, 200)
        assert [f["seq"] for f in frames] == list(range(100, 300))
        first, later = frames[0], frames[-1]
        assert first["value"] == first["clean"] and first["fault"] is None
        assert first["prediction"] is None and first["band_low"] is None
        assert later["band_low"] < later["prediction"] < later["band_high"]
        assert set(later["scores"]) == {"l1", "l2", "l3"}
        assert set(later) >= {"alarm", "static_alarm", "label", "commands", "step_ms"}
        assert later["step_ms"] > 0
        await stream.aclose()

    run(go())


def test_the_stream_ends_and_frees_its_slot(manager):
    async def go():
        stream = manager.events(manager.create(CHANNEL, LENGTH - 3, FAST))
        events = [event async for event in stream]
        assert [e["event"] for e in events if e["event"] != "alert"] == [
            "status", "frame", "frame", "frame", "end",
        ]
        assert events[-1]["data"]["reason"] == "end_of_stream"
        assert len(manager) == 0

    run(go())


def test_disconnect_frees_the_slot(manager):
    async def go():
        for _ in range(5):
            stream = manager.events(manager.create(CHANNEL, 0, FAST))
            await take(stream, 3)
            await stream.aclose()
            assert len(manager) == 0

    run(go())


def test_a_cancelled_reader_frees_the_slot(manager):
    async def go():
        stream = manager.events(manager.create(CHANNEL, 0, 1))

        async def read():
            async for _ in stream:
                pass

        task = asyncio.create_task(read())
        await asyncio.sleep(0.1)  # it is now waiting for the second frame
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(manager) == 0

    run(go())


def test_fifth_live_session_is_rejected(manager):
    async def go():
        streams = [manager.events(manager.create(CHANNEL, 0, FAST)) for _ in range(4)]
        for stream in streams:
            await anext(stream)
        with pytest.raises(TooManySessions):
            manager.create(CHANNEL, 0, FAST)
        await streams[0].aclose()
        manager.create(CHANNEL, 0, FAST)

    run(go())


def test_a_session_nobody_reads_is_closed_after_60_seconds():
    now = [0.0]
    manager = SessionManager(clock=lambda: now[0])

    async def go():
        read = manager.create(CHANNEL, 0, FAST)
        stream = manager.events(read)
        await anext(stream)
        unread = [manager.create(CHANNEL, 0, FAST) for _ in range(3)]
        now[0] = 59.0
        with pytest.raises(TooManySessions):
            manager.create(CHANNEL, 0, FAST)
        now[0] = 61.0
        manager.create(CHANNEL, 0, FAST)
        assert len(manager) == 2  # the one being read is never closed for being old
        with pytest.raises(UnknownSession):
            manager.events(unread[0])
        await stream.aclose()

    run(go())


def test_one_reader_per_session(manager):
    session = manager.create(CHANNEL, 0, FAST)
    manager.events(session)
    with pytest.raises(Busy):
        manager.events(session)


def test_bad_requests_take_no_slot(manager):
    with pytest.raises(UnknownChannel):
        manager.create("T-10", 0, 50)
    with pytest.raises(OutOfRange):
        manager.create(CHANNEL, LENGTH, 50)
    with pytest.raises(OutOfRange):
        manager.create(CHANNEL, -1, 50)
    assert len(manager) == 0
    with pytest.raises(UnknownSession):
        manager.events("nope")
    with pytest.raises(UnknownSession):
        manager.inject("nope", Mode.DRIFT, 2.0)
    assert manager.close("nope") is False


def test_a_missing_model_names_the_command_and_takes_no_slot(manager, monkeypatch, tmp_path):
    monkeypatch.setattr(sessions, "model_path", lambda *a: tmp_path / "gone.onnx")
    with pytest.raises(MissingArtifact, match="telemetry_engine.train.export"):
        manager.create(CHANNEL, 0, 50)
    assert len(manager) == 0


def test_injection_starts_next_frame_and_lasts_200(manager):
    async def go():
        session = manager.create(CHANNEL, 0, FAST)
        stream = manager.events(session)
        await take(stream, 10)
        assert manager.inject(session, Mode.DRIFT, 10.0) == 10
        frames = await take(stream, 201)
        assert [f["fault"]["frame"] for f in frames[:200]] == list(range(200))
        assert frames[0]["fault"] | {"frame": 0} == {"mode": "drift", "severity": 10.0, "frame": 0}
        assert frames[199]["value"] != frames[199]["clean"]
        assert frames[200]["fault"] is None and frames[200]["value"] == frames[200]["clean"]
        await stream.aclose()

    run(go())


def test_one_fault_at_a_time(manager):
    session = manager.create(CHANNEL, 0, FAST)
    manager.inject(session, Mode.DRIFT, 2.0)
    with pytest.raises(Busy):
        manager.inject(session, Mode.FROZEN, 1.0)


def test_a_severity_outside_the_design_is_refused(manager):
    session = manager.create(CHANNEL, 0, FAST)
    with pytest.raises(OutOfRange):
        manager.inject(session, Mode.DRIFT, 3.0)


def test_replay_needs_400_frames(manager):
    async def go():
        session = manager.create(CHANNEL, 0, FAST)
        stream = manager.events(session)
        await take(stream, 399)
        with pytest.raises(NotReady, match="400"):
            manager.inject(session, Mode.REPLAY, 0.0)
        await take(stream, 1)
        assert manager.inject(session, Mode.REPLAY, 0.0) == 400
        await stream.aclose()

    run(go())


def test_an_injected_fault_reaches_both_systems(manager):
    async def go():
        session = manager.create(CHANNEL, 0, FAST)
        stream = manager.events(session)
        await take(stream, 300)
        manager.inject(session, Mode.DRIFT, 10.0)
        kinds, frames = [], []
        while len(frames) < 200:
            event = await anext(stream)
            kinds.append(event["event"])
            if event["event"] == "frame":
                frames.append(event["data"])
        assert any(f["alarm"] for f in frames) and any(f["static_alarm"] for f in frames)
        assert "alert" in kinds
        await stream.aclose()

    run(go())


def test_slow_reader_pauses_the_producer(manager):
    async def go():
        session = manager.create(CHANNEL, 0, 200)
        stream = manager.events(session)
        seen = []
        for _ in range(5):
            seen += await take(stream, 1)
            await asyncio.sleep(0.1)  # 20 frames would be due at 200 per second
            assert manager.produced(session) == len(seen)
        assert [f["seq"] for f in seen] == [0, 1, 2, 3, 4]
        await stream.aclose()

    run(go())


def test_frames_are_paced_at_the_requested_speed(manager):
    async def go():
        stream = manager.events(manager.create(CHANNEL, 0, 100))
        await take(stream, 1)
        started = time.perf_counter()
        await take(stream, 50)
        assert 0.4 < time.perf_counter() - started < 1.5
        await stream.aclose()

    run(go())
