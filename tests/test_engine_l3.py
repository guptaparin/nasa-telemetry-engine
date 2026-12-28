"""The forecaster inside the engine. Reads the downloaded data (dev and train only)."""

import dataclasses

import numpy as np
import pytest

from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import Engine, build_profile
from telemetry_engine.layers.predictor import (
    LastValuePredictor,
    OrtPredictor,
    PrecomputedPredictor,
    predict_series,
)
from telemetry_engine.types import Frame

CONFIG = EngineConfig(
    margins={"bounds": 1.5, "flatline": 1.5, "slew": 1.5, "command": 1.0, "replay": 1.25},
    l2={"ewma": 0.02, "level_limit": 6.0, "roll_limit": 8.0},
    l3={"alpha": 0.3, "history": 512, "z_floor": 4.0, "eps_min": 0.5},
    debounce=3,
    layers=("l1", "l2", "l3"),
)
L3_ONLY = dataclasses.replace(CONFIG, layers=("l3",))
FRAMES = 1500


@pytest.fixture(scope="module")
def dev_channel():
    return load_channel(load_split().dev[0], Access.DEV)


@pytest.fixture(scope="module")
def model_path(dev_channel):
    return REPO_ROOT / "artifacts" / f"{dev_channel.spacecraft.lower()}_fp32.onnx"


@pytest.fixture(scope="module")
def profile(dev_channel, model_path):
    return build_profile(dev_channel.chan_id, model_path)


def frames(data, n=FRAMES):
    return [Frame(i, float(data.test[i]), data.test_cmd[i]) for i in range(min(n, len(data.test)))]


def run(engine, data, n=FRAMES):
    return [engine.step(f) for f in frames(data, n)]


def scaled(profile, values):
    return profile.scaler.transform(values).astype(np.float32)


def test_streaming_matches_precomputed(dev_channel, profile, model_path):
    preds = predict_series(model_path, scaled(profile, dev_channel.test), dev_channel.test_cmd)
    a = run(Engine(profile, CONFIG, OrtPredictor(model_path)), dev_channel)
    b = run(Engine(profile, CONFIG, PrecomputedPredictor(preds)), dev_channel)
    assert [v.alarm for v in a] == [v.alarm for v in b]
    np.testing.assert_allclose(
        [v.scores["l3"] for v in a], [v.scores["l3"] for v in b], atol=1e-3
    )


def test_warmup_is_silent(dev_channel, profile, model_path):
    verdicts = run(Engine(profile, L3_ONLY, OrtPredictor(model_path)), dev_channel, 140)
    assert all(v.pred is None and v.band is None and v.scores["l3"] == 0 for v in verdicts[:128])
    assert not any(v.alarm for v in verdicts[:128])
    assert all(v.pred is not None for v in verdicts[128:])


def test_prediction_and_band_are_in_raw_units(dev_channel, profile):
    engine = Engine(profile, L3_ONLY, LastValuePredictor())
    v = run(engine, dev_channel, 129)[-1]
    assert v.pred == pytest.approx(dev_channel.test[127], abs=1e-6)
    low, high = v.band
    assert low < v.pred < high
    assert (high - low) / 2 >= 0.5 * profile.scaler.scale * (1 - 1e-9)  # at least eps_min


def test_a_large_error_is_named_as_forecast(dev_channel, profile, model_path):
    engine = Engine(profile, L3_ONLY, OrtPredictor(model_path))
    stream = frames(dev_channel, 400)
    for f in stream[:300]:
        engine.step(f)
    out = [
        engine.step(Frame(f.seq, f.value + 100 * profile.scaler.scale, f.cmd))
        for f in stream[300:310]
    ]
    assert out[0].scores["l3"] >= 1 and "forecast" in out[0].reasons and out[2].alarm


def test_a_long_gap_restarts_the_forecaster_warmup(dev_channel, profile, model_path):
    engine = Engine(profile, L3_ONLY, OrtPredictor(model_path))
    run(engine, dev_channel, 200)
    v = engine.step(Frame(1000, float(dev_channel.test[200]), dev_channel.test_cmd[200]))
    assert v.pred is None and "sequence_gap" in v.reasons


def test_state_is_constant_and_counts_the_forecaster(dev_channel, profile, model_path):
    engine = Engine(profile, CONFIG, OrtPredictor(model_path))
    before = engine.state_bytes
    run(engine, dev_channel, 300)
    without = Engine(profile, dataclasses.replace(CONFIG, layers=("l1", "l2")), None)
    assert engine.state_bytes == before
    assert before >= without.state_bytes + 512 * 8 + 128 * 4


def test_forecaster_layer_needs_a_predictor(profile):
    with pytest.raises(ValueError, match="predictor"):
        Engine(profile, L3_ONLY, None)


def test_seed_errors_come_from_the_last_fifth_of_train(dev_channel, profile):
    n = len(dev_channel.train)
    assert len(profile.seed_errors) == n - max(int(n * 0.8), 128)
    assert np.isfinite(profile.seed_errors).all() and (profile.seed_errors >= 0).all()


def test_last_value_profile_seeds_from_last_value_errors(dev_channel):
    got = build_profile(dev_channel.chan_id, None)
    values = scaled(got, dev_channel.train)
    cut = max(int(len(values) * 0.8), 128)
    np.testing.assert_allclose(got.seed_errors, np.abs(np.diff(values))[cut - 1 :], atol=1e-7)


def test_engine_with_the_forecaster_is_causal(dev_channel, profile, model_path):
    stream = frames(dev_channel, 600)
    changed = stream[:400] + [Frame(f.seq, -f.value - 1, f.cmd) for f in stream[400:]]
    a, b = (
        [engine.step(f) for f in variant]
        for engine, variant in (
            (Engine(profile, CONFIG, OrtPredictor(model_path)), stream),
            (Engine(profile, CONFIG, OrtPredictor(model_path)), changed),
        )
    )
    assert a[:400] == b[:400] and a[400:] != b[400:]
