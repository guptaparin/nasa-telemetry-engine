import json
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from telemetry_engine.api.app import create_app
from telemetry_engine.api.sessions import SessionManager
from telemetry_engine.data import channels
from telemetry_engine.data.channels import label_table
from telemetry_engine.data.split import load_split

CHANNEL = load_split().dev[0]
LENGTH = label_table()[CHANNEL].test_length
BODY = {"channel": CHANNEL, "start": 0, "speed": 200}


@pytest.fixture
def manager():
    return SessionManager()


@pytest.fixture
def client(manager):
    with TestClient(create_app(manager)) as client:
        yield client


def events(lines):
    """(event, data) pairs of an SSE line iterator; pings are skipped."""
    name = None
    for line in lines:
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: ") and name:
            yield name, json.loads(line[len("data: ") :])


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["served_model"] == "fp32"
    assert body["data"] == {"channels": 81}
    assert len(body["config_sha256"]) == 64


def test_channels(client):
    rows = client.get("/api/channels").json()["channels"]
    assert len(rows) == 81
    row = next(r for r in rows if r["id"] == "P-2")
    assert row["spacecraft"] == "SMAP" and row["length"] > 0
    assert row["split"] in ("dev", "test") and isinstance(row["flat"], bool)
    assert [(e["start"], e["end"]) for e in row["events"]] == [(5300, 6575)]
    assert sum(r["split"] == "test" for r in rows) == 57


def test_session_lifecycle(client, manager):
    created = client.post("/api/sessions", json=BODY | {"start": LENGTH - 2})
    assert created.status_code == 200
    session = created.json()["session_id"]
    injected = client.post(
        f"/api/sessions/{session}/inject", json={"mode": "drift", "severity": 2}
    )
    assert injected.json() == {"mode": "drift", "severity": 2.0, "starts_at": LENGTH - 2}
    with client.stream("GET", f"/api/sessions/{session}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        seen = list(events(response.iter_lines()))
    names = [name for name, _ in seen if name != "alert"]
    assert names == ["status", "frame", "frame", "end"]
    assert seen[1][1]["fault"] == {"mode": "drift", "severity": 2.0, "frame": 0}
    assert len(manager) == 0


def test_delete_stops_a_session(client, manager):
    session = client.post("/api/sessions", json=BODY).json()["session_id"]
    assert client.delete(f"/api/sessions/{session}").status_code == 204
    assert len(manager) == 0
    assert client.delete(f"/api/sessions/{session}").status_code == 404
    assert client.get(f"/api/sessions/{session}/events").status_code == 404


def test_unknown_things_are_404(client):
    assert client.post("/api/sessions", json=BODY | {"channel": "T-10"}).status_code == 404
    assert client.get("/api/sessions/nope/events").status_code == 404
    assert client.delete("/api/sessions/nope").status_code == 404
    inject = {"mode": "drift", "severity": 2}
    assert client.post("/api/sessions/nope/inject", json=inject).status_code == 404
    assert client.get("/api/results/nope").status_code == 404


@pytest.mark.parametrize(
    "change",
    [{"speed": 0}, {"speed": 201}, {"start": -1}, {"start": LENGTH}, {"channel": 5}],
)
def test_bad_session_requests_are_422(client, manager, change):
    assert client.post("/api/sessions", json=BODY | change).status_code == 422
    assert len(manager) == 0


def test_bad_injections(client):
    session = client.post("/api/sessions", json=BODY).json()["session_id"]
    url = f"/api/sessions/{session}/inject"
    assert client.post(url, json={"mode": "melt", "severity": 1}).status_code == 422
    assert client.post(url, json={"mode": "drift", "severity": 3}).status_code == 422
    early = client.post(url, json={"mode": "replay", "severity": 0})
    assert early.status_code == 409 and "400" in early.json()["detail"]
    assert client.post(url, json={"mode": "drift", "severity": 2}).status_code == 200
    assert client.post(url, json={"mode": "drift", "severity": 2}).status_code == 409


def test_a_fifth_session_is_429(client):
    for _ in range(4):
        assert client.post("/api/sessions", json=BODY).status_code == 200
    assert client.post("/api/sessions", json=BODY).status_code == 429


@pytest.mark.parametrize("name", ["test_eval", "fault_campaign", "edge_bench", "provenance"])
def test_saved_results_are_served_as_written(client, name):
    response = client.get(f"/api/results/{name}")
    assert response.status_code == 200 and response.json()
    assert response.headers["content-type"] == "application/json"


@pytest.mark.parametrize(
    "name", ["data_audit", "test_runs", "..%2Fdata%2Fsplit", "..", "%2E%2E%2Ftest_eval"]
)
def test_only_the_four_results_are_served(client, name):
    assert client.get(f"/api/results/{name}").status_code == 404


@pytest.mark.parametrize(
    "name,command",
    [
        ("test_eval", "telemetry_engine.eval.run_test"),
        ("fault_campaign", "telemetry_engine.faults.campaign"),
        ("edge_bench", "telemetry_engine.bench.latency"),
        ("provenance", "telemetry_engine.eval.run_test"),
    ],
)
def test_a_missing_result_is_503_with_the_command(tmp_path, name, command):
    response = TestClient(create_app(results_dir=tmp_path)).get(f"/api/results/{name}")
    assert response.status_code == 503 and command in response.json()["detail"]


@pytest.mark.parametrize("path", ["/api/health", "/api/channels"])
def test_missing_data_is_503_with_the_command(client, monkeypatch, tmp_path, path):
    monkeypatch.setattr(channels, "RAW_ROOT", tmp_path / "empty")
    response = client.get(path)
    assert response.status_code == 503
    assert "telemetry_engine.data.download" in response.json()["detail"]


def test_cors_allows_only_the_console(client):
    for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    evil = client.get("/api/health", headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in evil.headers
    preflight = client.options(
        "/api/sessions",
        headers={"Origin": "http://evil.test", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status_code == 400
    assert "access-control-allow-origin" not in preflight.headers


@contextmanager
def live_server(manager):
    config = uvicorn.Config(
        create_app(manager), host="127.0.0.1", port=0, log_level="warning",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join(10)


def wait_for(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def open_stream(client, body=BODY):
    """A connected stream that has delivered three frames, and its context manager."""
    session = client.post("/api/sessions", json=body).json()["session_id"]
    context = client.stream("GET", f"/api/sessions/{session}/events")
    response = context.__enter__()
    frames = 0
    stream = events(response.iter_lines())
    for name, _ in stream:
        frames += name == "frame"
        if frames == 3:
            break
    return session, context, stream


# speed 1: the server is asleep between frames when the reader goes away
@pytest.mark.parametrize("speed", [200, 1])
def test_dropping_the_connection_frees_the_slot_at_once(manager, speed):
    with live_server(manager) as client:
        for _ in range(5):
            _, context, _ = open_stream(client, BODY | {"speed": speed})
            assert len(manager) == 1
            context.__exit__(None, None, None)
            wait_for(lambda: len(manager) == 0, seconds=2)


def test_a_reload_while_four_are_open_gets_the_freed_slot(manager):
    with live_server(manager) as client:
        streams = [open_stream(client) for _ in range(4)]
        assert client.post("/api/sessions", json=BODY).status_code == 429
        streams[0][1].__exit__(None, None, None)
        wait_for(lambda: len(manager) == 3, seconds=2)
        streams[0] = open_stream(client)
        for _, context, _ in streams:
            context.__exit__(None, None, None)
        wait_for(lambda: len(manager) == 0, seconds=2)


def test_a_second_reader_is_409(manager):
    with live_server(manager) as client:
        session, context, _ = open_stream(client)
        assert client.get(f"/api/sessions/{session}/events").status_code == 409
        context.__exit__(None, None, None)


def test_a_slow_reader_loses_no_frames(manager):
    with live_server(manager) as client:
        _, context, stream = open_stream(client)
        seen = []
        for name, data in stream:
            if name == "frame":
                seen.append(data["seq"])
                time.sleep(0.02)  # four times slower than the session produces
            if len(seen) == 60:
                break
        assert seen == list(range(3, 63))
        context.__exit__(None, None, None)


def test_a_reader_gone_before_the_session_was_built_holds_no_slot():
    # a tab reloaded while POST /api/sessions is still running never learns the id it must delete
    built = threading.Event()

    class SlowManager(SessionManager):
        def create(self, *args):
            time.sleep(0.5)
            session = super().create(*args)
            built.set()
            return session

    manager = SlowManager()
    with live_server(manager) as client:
        body = json.dumps(BODY).encode()
        for _ in range(5):
            built.clear()
            with socket.create_connection((client.base_url.host, client.base_url.port)) as sock:
                sock.sendall(
                    b"POST /api/sessions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                time.sleep(0.1)  # the request has arrived; the tab reloads
            assert built.wait(10)
            wait_for(lambda: len(manager) == 0, seconds=2)


def test_the_api_does_not_import_torch():
    code = "import sys, telemetry_engine.api.app; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
