import json

import numpy as np
import pytest

from telemetry_engine.bench import latency


def test_summarize_known_array():
    ns = np.arange(1, 101) * 1_000_000  # 1 ms .. 100 ms
    s = latency.summarize(ns)
    assert s == pytest.approx({"p50_ms": 50.5, "p95_ms": 95.05, "p99_ms": 99.01})


def test_defaults_are_the_published_protocol():
    assert latency.THREADS == (1, 2, 4, 8, 14)
    assert (latency.REPEATS, latency.FRAMES, latency.WARMUP) == (5, 10_000, 1_000)


def test_model_report_has_environment_sizes_memory_and_repeats(tmp_path):
    out = tmp_path / "edge.json"
    latency.run_model(out, frames=20, warmup=5, threads=(1, 2), spacecraft=("SMAP",))
    doc = json.loads(out.read_text("utf-8"))["model"]
    assert doc["cpu"] and doc["os"] and doc["power"]["on_ac"] is not None
    assert {"python", "numpy", "onnxruntime"} <= set(doc["versions"])
    assert (doc["frames"], doc["warmup"], doc["repeats"]) == (20, 5, 5)
    for precision in ("fp32", "int8"):
        model = doc["models"]["smap"][precision]
        assert model["file_kb"] > 0 and set(model["threads"]) == {"1", "2"}
        for at in model["threads"].values():
            assert len(at["repeats"]) == 5
            low, high = at["range"]["p95_ms"]
            assert 0 < low <= at["median"]["p95_ms"] <= high
            assert at["rss_mb"] > 0 and at["rss_added_mb"] > 0


def test_engine_report_times_the_tuned_hybrid_and_keeps_the_model_section(tmp_path):
    out = tmp_path / "edge.json"
    out.write_text('{"model": {"kept": true}}', encoding="utf-8")
    latency.run_engine(out, frames=200, warmup=150, threads=(1,), spacecraft=("SMAP",))
    doc = json.loads(out.read_text("utf-8"))
    assert doc["model"] == {"kept": True}
    engine = doc["engine"]
    assert engine["cpu"] and engine["power"]["on_ac"] is not None
    assert (engine["frames"], engine["warmup"], engine["repeats"]) == (200, 150, 5)
    assert engine["budget_p95_ms"] == 5.0 and isinstance(engine["within_budget"], bool)
    for precision in ("fp32", "int8"):
        row = engine["models"]["smap"][precision]
        assert row["layers"] == ["l1", "l2", "l3"] and row["state_bytes"] > 0 and row["channel"]
        at = row["threads"]["1"]
        assert len(at["repeats"]) == 5 and 0 < at["median"]["p50_ms"] <= at["median"]["p99_ms"]


def test_the_timed_channel_runs_every_guard():
    channel = latency.busiest_channel("SMAP")
    assert channel.train_cmd.shape[1] == 24 and channel.train.std() >= 0.01
