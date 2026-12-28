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


def test_engine_scope_is_refused_until_the_engine_has_a_forecaster():
    with pytest.raises(SystemExit, match="Task 4.3"):
        latency.main(["--scope", "engine"])
