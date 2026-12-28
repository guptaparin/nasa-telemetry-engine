"""The local HTTP API of design §8, for the console on this machine only.

    python -m telemetry_engine.api.app   # http://127.0.0.1:8000

Missing data, models or results give a 503 that names the command which creates them.
"""

import json
from functools import cache
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette import EventSourceResponse

from telemetry_engine.api import schemas, sessions
from telemetry_engine.data.channels import Access, check_present, label_table, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.manifest import ChecksumError
from telemetry_engine.data.scaling import is_flat
from telemetry_engine.data.split import load_split
from telemetry_engine.eval.run_test import config_sha256

ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
RESULTS_DIR = REPO_ROOT / "results"
# result name -> the module that writes it
RESULTS = {
    "test_eval": "telemetry_engine.eval.run_test",
    "fault_campaign": "telemetry_engine.faults.campaign",
    "edge_bench": "telemetry_engine.bench.latency --scope engine",
    "provenance": "telemetry_engine.eval.run_test",
}
STATUS = {
    sessions.UnknownChannel: (404, "unknown channel"),
    sessions.UnknownSession: (404, "unknown session"),
    sessions.TooManySessions: (429, None),
    sessions.Busy: (409, None),
    sessions.NotReady: (409, None),
    sessions.OutOfRange: (422, None),
    sessions.MissingArtifact: (503, None),
    FileNotFoundError: (503, None),
    ChecksumError: (503, None),
}


@cache
def _flat(chan_id: str) -> bool:
    return is_flat(load_channel(chan_id, Access.TRAIN).train)


def create_app(
    manager: sessions.SessionManager | None = None, results_dir: Path = RESULTS_DIR
) -> FastAPI:
    if manager is None:  # an empty manager is falsy, so "or" would replace it
        manager = sessions.SessionManager()
    app = FastAPI(title="Telemetry engine")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["content-type"],
    )

    def report(request: Request, error: Exception) -> JSONResponse:
        status, detail = next(v for kind, v in STATUS.items() if isinstance(error, kind))
        return JSONResponse({"detail": detail or str(error)}, status)

    for kind in STATUS:
        app.add_exception_handler(kind, report)

    @app.get("/api/health")
    def health() -> schemas.Health:
        _, served = sessions.settings()
        for spacecraft in ("SMAP", "MSL"):
            sessions.served_model(spacecraft, served)
        return schemas.Health(
            status="ok",
            served_model=served,
            config_sha256=config_sha256(),
            data=schemas.DataStatus(channels=check_present()),
        )

    @app.get("/api/channels")
    def channels() -> schemas.Channels:
        check_present()
        dev = set(load_split().dev)
        return schemas.Channels(
            channels=[
                schemas.Channel(
                    id=chan,
                    spacecraft=labels.spacecraft,
                    split="dev" if chan in dev else "test",
                    flat=_flat(chan),
                    length=labels.test_length,
                    events=[
                        schemas.Event(start=e.start, end=e.end, kind=kind)
                        for e, kind in zip(labels.events, labels.classes, strict=True)
                    ],
                )
                for chan, labels in sorted(label_table().items())
            ]
        )

    @app.post("/api/sessions")
    async def create_session(
        body: schemas.SessionRequest, request: Request
    ) -> schemas.SessionCreated:
        # building a session takes a moment, so it runs on a worker thread
        session_id = await run_in_threadpool(manager.create, body.channel, body.start, body.speed)
        if await request.is_disconnected():  # nobody left to learn the id or delete it
            manager.close(session_id)
        return schemas.SessionCreated(session_id=session_id)

    @app.get("/api/sessions/{session_id}/events")
    async def session_events(session_id: str) -> EventSourceResponse:
        stream = manager.events(session_id)  # raises before any response is sent

        async def encoded():
            try:
                async for event in stream:
                    yield {"event": event["event"], "data": json.dumps(event["data"])}
            finally:
                await stream.aclose()

        async def gone(message) -> None:
            manager.close(session_id)  # also covers a reader that left before the first event

        return EventSourceResponse(
            encoded(),
            client_close_handler_callable=gone,
            send_timeout=manager.idle_seconds,  # a reader that stops reading is not a reader
        )

    @app.post("/api/sessions/{session_id}/inject")
    async def inject(session_id: str, body: schemas.InjectRequest) -> schemas.Injected:
        starts_at = manager.inject(session_id, body.mode, body.severity)
        return schemas.Injected(mode=body.mode, severity=body.severity, starts_at=starts_at)

    @app.delete("/api/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> None:
        if not manager.close(session_id):
            raise sessions.UnknownSession(session_id)

    @app.get("/api/results/{name}")
    def result(name: str) -> Response:
        if name not in RESULTS:
            raise HTTPException(404, "unknown result")
        path = results_dir / f"{name}.json"
        if not path.is_file():
            detail = f"results/{name}.json is missing. Run: python -m {RESULTS[name]}"
            raise HTTPException(503, detail)
        return Response(path.read_bytes(), media_type="application/json")

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, timeout_graceful_shutdown=2)
