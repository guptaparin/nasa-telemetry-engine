import numpy as np
import pytest

from telemetry_engine.data.scaling import Scaler, fit_scaler
from telemetry_engine.layers.guards import Guards, fit_guards
from telemetry_engine.types import Frame

NAMES = ("bounds", "flatline", "slew", "command")
EDGES = range(50, 1950, 100)  # 19 activations


def no_cmds(n):
    return np.zeros((n, 3))


def guards(train, margin=1.25):
    values, cmds = train if isinstance(train, tuple) else (train, no_cmds(len(train)))
    scaler = fit_scaler(values)
    profile = fit_guards(values, cmds, scaler)
    return Guards(profile, scaler, dict.fromkeys(NAMES, margin))


def run(g, data):
    """Per-guard maximum score over a whole series."""
    values, cmds = data if isinstance(data, tuple) else (data, no_cmds(len(data)))
    worst = dict.fromkeys(NAMES, 0.0)
    for seq, (value, cmd) in enumerate(zip(values, cmds, strict=True)):
        for name, score in g.update(Frame(seq, float(value), cmd)).items():
            worst[name] = max(worst[name], score)
    return worst


@pytest.fixture
def sine():
    return np.sin(np.arange(2000) * 2 * np.pi / 97)


@pytest.fixture
def train(sine):
    return sine + np.random.default_rng(20261228).normal(0, 0.01, len(sine))


@pytest.fixture
def cmd_series():
    """Command 0 rises every 100 frames and the value answers 3 frames later."""
    values = np.random.default_rng(20261228).normal(0, 0.01, 2000)
    cmds = no_cmds(2000)
    for edge in EDGES:
        cmds[edge : edge + 5, 0] = 1
        values[edge + 3 : edge + 40] += 1.0
    return values, cmds


def drop_responses(series, count):
    values, cmds = series[0].copy(), series[1]
    for edge in list(EDGES)[5 : 5 + count]:
        values[edge + 3 : edge + 40] -= 1.0
    return values, cmds


def with_spike(x):
    y = x.copy()
    y[500] += 3
    return y


def with_offset(x, k):
    y = x.copy()
    y[500:600] += k
    return y


def with_hold(x, n):
    y = x.copy()
    y[500 : 500 + n] = y[500]
    return y


def test_nominal_train_replay_is_silent(train):
    assert max(run(guards(train, 1.25), train).values()) < 1


def test_limits_learned_from_train_are_not_exceeded_by_train_at_margin_one(train):
    assert max(run(guards(train, 1.0), train).values()) < 1


def test_each_fault_trips_its_guard(sine):
    assert run(guards(sine), with_spike(sine))["slew"] >= 1
    assert run(guards(sine), with_offset(sine, 5))["bounds"] >= 1
    assert run(guards(sine), with_hold(sine, 200))["flatline"] >= 1


def test_flat_channel_disables_flatline():
    p = fit_guards(np.ones(400), no_cmds(400), Scaler(1, 0.05))
    assert not p.eligible["flatline"]
    assert not p.eligible["slew"]  # train never moves, so there is no basis for a step limit
    g = Guards(p, Scaler(1, 0.05), dict.fromkeys(NAMES, 1.0))
    assert max(run(g, np.ones(1000)).values()) == 0


def test_command_with_a_response_is_eligible(cmd_series):
    values, cmds = cmd_series
    p = fit_guards(values, cmds, fit_scaler(values))
    assert p.eligible["command"] and p.responsive_cmds == {0: 1.0}


def test_two_missing_responses_alarm_but_one_does_not(cmd_series):
    assert run(guards(cmd_series, 1.0), drop_responses(cmd_series, 1))["command"] < 1
    assert run(guards(cmd_series, 1.0), drop_responses(cmd_series, 2))["command"] >= 1


def test_command_alarm_is_held_for_ten_frames_then_clears(cmd_series):
    g = guards(cmd_series, 1.0)
    values, cmds = drop_responses(cmd_series, 2)
    hit = [
        seq
        for seq, (v, c) in enumerate(zip(values, cmds, strict=True))
        if g.update(Frame(seq, float(v), c))["command"] >= 1
    ]
    assert hit == list(range(660, 670))  # second silent activation at 650, judged 10 later


def test_a_guard_without_a_margin_is_disabled(sine):
    scaler = fit_scaler(sine)
    g = Guards(fit_guards(sine, no_cmds(len(sine)), scaler), scaler, {})
    assert max(run(g, with_offset(sine, 5)).values()) == 0
