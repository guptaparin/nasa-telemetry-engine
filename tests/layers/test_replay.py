import numpy as np

from telemetry_engine.data.scaling import fit_scaler
from telemetry_engine.layers.guards import fit_guards
from telemetry_engine.layers.replay import ReplayGuard, longest_natural_run


def no_cmds(n):
    return np.zeros((n, 3))


def signal(n=1200):
    """A slow wander plus sample noise: nothing in it repeats by itself."""
    rng = np.random.default_rng(20261228)
    return np.cumsum(rng.normal(0, 0.02, n)) + rng.normal(0, 0.3, n)


def with_replay(x, start=1000, lag=600, n=200, sigma=0.0):
    scale = fit_scaler(x[:start]).scale
    y = x.copy()
    noise = np.random.default_rng(7).normal(0, sigma * scale, n)
    y[start : start + n] = y[start - lag : start - lag + n] + noise
    return y


def feed(x, train=None, margin=1.25):
    train = signal()[:1000] if train is None else train
    scale = fit_scaler(train).scale
    g = ReplayGuard(longest_natural_run(train, scale), scale, margin, eligible=True)
    return g, np.array([g.update(float(v)) for v in x])


def test_exact_replay_is_found_with_its_lag():
    g, s = feed(with_replay(signal()))
    assert s[1000:1200].max() >= 1 and g.lag == 600
    assert s[:1000].max() < 1


def test_noise_above_tolerance_evades():  # documented blind spot
    assert feed(with_replay(signal(), sigma=1.0))[1].max() < 1


def test_constant_signal_never_alarms():
    assert feed(np.ones(3000), train=np.ones(1000))[1].max() == 0


def test_lag_is_none_without_a_replay():
    g, _ = feed(signal())
    assert g.lag is None


def test_replay_beyond_the_buffer_is_not_seen():  # documented blind spot
    x = signal(3400)
    assert feed(with_replay(x, start=3100, lag=2100))[1].max() < 1


def test_longest_natural_run_counts_matches_at_one_lag():
    x = np.arange(400, dtype=float)
    x[200:250] = x[100:150]  # 50 frames repeat at lag 100
    assert longest_natural_run(x, scale=1.0) == 50
    assert longest_natural_run(x[:60], scale=1.0) == 0  # shorter than the smallest lag


def test_ineligible_guard_is_silent():
    g = ReplayGuard(0, 1.0, 1.0, eligible=False)
    assert max(g.update(float(v)) for v in with_replay(signal())) == 0


def test_periodic_train_abstains():
    sine = np.sin(np.arange(2000) * 2 * np.pi / 100)
    assert not fit_guards(sine, no_cmds(len(sine)), fit_scaler(sine)).eligible["replay"]


def test_flat_train_abstains():
    flat = 1 + np.random.default_rng(1).normal(0, 0.005, 2000)
    assert not fit_guards(flat, no_cmds(len(flat)), fit_scaler(flat)).eligible["replay"]


def test_varied_train_is_eligible_and_records_its_natural_run():
    train = signal()
    profile = fit_guards(train, no_cmds(len(train)), fit_scaler(train))
    assert profile.eligible["replay"]
    assert profile.natural_replay_run == longest_natural_run(train, fit_scaler(train).scale)
