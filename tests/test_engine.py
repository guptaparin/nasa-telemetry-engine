import dataclasses

import numpy as np
import pytest

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.config import EngineConfig
from telemetry_engine.data.scaling import fit_scaler
from telemetry_engine.engine import ChannelProfile, Engine
from telemetry_engine.layers.guards import fit_guards
from telemetry_engine.types import Frame

CONFIG = EngineConfig(
    margins={"bounds": 1.5, "flatline": 1.5, "slew": 1.5, "command": 1.0, "replay": 1.25},
    l2={"ewma": 0.02, "level_limit": 6.0, "roll_limit": 8.0},
    l3={},
    debounce=3,
    layers=("l1", "l2"),
)
NO_CMD = np.zeros(3)


def noise(seed, n=2000):
    return np.random.default_rng(seed).normal(0, 0.1, n)


def profile_for(train):
    scaler = fit_scaler(train)
    guards = fit_guards(train, np.zeros((len(train), 3)), scaler)
    return ChannelProfile("X-1", "SMAP", scaler, guards, np.zeros(0))


@pytest.fixture
def make_engine():
    profile = profile_for(noise(1, 4000))
    return lambda config=CONFIG: Engine(profile, config, None)


@pytest.fixture
def engine(make_engine):
    return make_engine()


@pytest.fixture
def quiet():
    return noise(2, 800)


@pytest.fixture
def xs():
    return noise(3, 1000)


def frames(values, start=0):
    return [Frame(start + i, float(v), NO_CMD) for i, v in enumerate(values)]


def run(engine, values):
    return [engine.step(f) for f in frames(values)]


def with_value(values, at, bad):
    y = values.copy()
    y[at] = bad
    return y


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nan_alarms_then_recovers(engine, quiet, bad):
    v = run(engine, with_value(quiet, 300, bad))
    assert v[300].alarm and "invalid_value" in v[300].reasons and v[300].fused >= 1
    assert not any(x.alarm for x in v[301:])


def test_nan_on_the_first_frame_does_not_poison_later_frames(engine, quiet):
    v = run(engine, with_value(quiet, 0, np.nan))
    assert v[0].alarm and not any(x.alarm for x in v[1:])
    assert all(np.isfinite(x.fused) for x in v)


def test_nan_command_is_invalid_too(engine, quiet):
    run(engine, quiet[:10])
    v = engine.step(Frame(10, 0.0, np.array([0.0, np.nan, 0.0])))
    assert v.alarm and "invalid_value" in v.reasons


def test_sequence_gap_restarts_warmup(engine, quiet):
    run(engine, quiet)
    v = engine.step(Frame(len(quiet) + 500, 0.0, NO_CMD))
    assert v.alarm and "sequence_gap" in v.reasons
    assert len(engine.replay_history) == 1  # history from before the gap is gone


def test_short_gap_alarms_but_keeps_history(engine, quiet):
    run(engine, quiet)
    v = engine.step(Frame(len(quiet) + 5, 0.0, NO_CMD))
    assert "sequence_gap" in v.reasons and len(engine.replay_history) == len(quiet) + 1


def test_engine_is_causal(make_engine, xs):
    a = run(make_engine(), xs)
    b = run(make_engine(), np.r_[xs[:700], xs[700:] * -1])
    assert a[:700] == b[:700] and a[700:] != b[700:]


def test_state_is_constant_size(engine, xs):
    n = engine.state_bytes
    run(engine, xs)
    assert engine.state_bytes == n and n > 0


def test_state_counts_the_stored_command_row(make_engine, xs):
    engine = make_engine(dataclasses.replace(CONFIG, layers=()))
    assert engine.state_bytes == NO_CMD.nbytes  # allocated at start, before any frame
    run(engine, xs[:10])
    assert engine.state_bytes == NO_CMD.nbytes


def test_debounce_needs_consecutive_frames(engine, quiet):
    v = run(engine, with_value(quiet, 300, 2.0))  # one-frame spike
    assert v[300].fused >= 1 and not any(x.alarm for x in v)
    step = quiet.copy()
    step[300:320] += 2.0
    engine2 = Engine(engine.profile, CONFIG, None)
    v = run(engine2, step)
    assert not v[301].alarm and v[302].alarm


def test_alarm_names_its_reason(engine, quiet):
    y = quiet.copy()
    y[300:320] += 2.0
    v = run(engine, y)[302]
    assert "bounds" in v.reasons and v.scores["l1"] >= 1 and v.fused == max(v.scores.values())


def test_layers_can_be_run_alone(make_engine, quiet):
    y = quiet.copy()
    y[300:320] += 2.0
    for layer in ("l1", "l2"):
        v = run(make_engine(dataclasses.replace(CONFIG, layers=(layer,))), y)
        assert set(v[0].scores) == {layer}


def test_forecaster_layer_needs_a_predictor(make_engine):
    with pytest.raises(ValueError):
        make_engine(dataclasses.replace(CONFIG, layers=("l3",)))


def test_config_round_trips_and_hashes_stably():
    again = EngineConfig.from_json(CONFIG.to_json())
    assert again == CONFIG and again.sha256() == CONFIG.sha256()
    assert dataclasses.replace(CONFIG, debounce=5).sha256() != CONFIG.sha256()


def test_static_baseline_only_sees_the_train_limits(quiet):
    profile = profile_for(noise(1, 4000))
    y = quiet.copy()
    y[300:320] += 2.0
    v = run(StaticBaseline(profile, margin=1.0), y)
    assert [x.alarm for x in v[298:322]] == [False] * 2 + [True] * 20 + [False] * 2
    assert v[300].reasons == ["static"]


def test_static_baseline_handles_bad_input_like_the_engine(quiet):
    base = StaticBaseline(profile_for(noise(1, 4000)), margin=1.0)
    v = run(base, with_value(quiet, 300, np.nan))
    assert v[300].alarm and v[300].reasons == ["invalid_value"]
    assert "sequence_gap" in base.step(Frame(2000, 0.0, NO_CMD)).reasons


@pytest.mark.parametrize("margin", [0.0, 1.0, 1.25, 1.5, 3.0])
def test_static_limits_are_the_widest_values_the_baseline_accepts(margin):
    for seed in range(20):
        profile = profile_for(noise(seed, 500))
        baseline = StaticBaseline(profile, margin)
        lo, hi = baseline.limits
        width = margin * profile.scaler.scale
        assert lo == pytest.approx(profile.guards.lo - width)
        assert hi == pytest.approx(profile.guards.hi + width)
        assert not any(v.alarm for v in run(baseline, [lo, hi]))
