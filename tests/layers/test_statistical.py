import numpy as np
import pytest

from telemetry_engine.data.scaling import fit_scaler
from telemetry_engine.layers.statistical import Statistical


@pytest.fixture
def quiet():
    return np.random.default_rng(20261228).normal(0, 0.1, 1500)


def scores(x, scaler=None, **limits):
    scaler = scaler or fit_scaler(x[:500])
    args = {"ewma": 0.02, "level_limit": 4, "roll_limit": 6} | limits
    layer = Statistical(scaler, **args)
    return np.array([layer.update(float(v)) for v in x])


def test_slow_drift_is_caught(quiet):
    ramp = np.r_[np.zeros(500), np.linspace(0, 1.0, 1000)]  # ten scale units
    assert scores(quiet + ramp)[-1] >= 1


def test_quiet_signal_stays_low(quiet):
    assert scores(quiet).max() < 1


def test_local_outlier_is_caught_by_the_rolling_z(quiet):
    x = quiet.copy()
    x[800] += 1.0
    s = scores(x, level_limit=1e9)
    assert s[800] >= 1 and s[:800].max() < 1


def test_constant_window_has_finite_score():
    s = scores(np.ones(500))
    assert np.isfinite(s).all() and s.max() == 0


def test_current_frame_is_not_in_its_own_window():
    x = np.r_[np.zeros(100), 3.0]
    s = scores(x, scaler=fit_scaler(np.zeros(500)), level_limit=1e9, roll_limit=1)
    assert s[-1] == pytest.approx(3.0 / 0.05)  # median 0, MAD floored at 0.05
