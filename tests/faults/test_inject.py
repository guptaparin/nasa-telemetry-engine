import numpy as np
import pytest

from telemetry_engine.faults.inject import (
    SEVERITIES,
    Injector,
    Mode,
    inject_array,
    is_noop,
)
from telemetry_engine.stream.ring import Ring

SCALE = 0.1
XS = np.random.default_rng(1).normal(0, SCALE, 900)
LIMITS = (float(XS.min()) - SCALE, float(XS.max()) + SCALE)


def inject(mode, severity=None, **kwargs):
    kwargs = {"scale": SCALE, "static_limits": LIMITS} | kwargs
    return inject_array(XS, 500, mode, severity, **kwargs)


def test_every_mode_has_the_severities_of_the_design():
    assert SEVERITIES == {
        Mode.DRIFT: [2.0, 5.0, 10.0],
        Mode.FROZEN: [1.0],
        Mode.REPLAY: [0.0, 0.05, 0.2],
        Mode.STEALTH_BIAS: [0.5, 1.0, 2.0],
        Mode.NOISE_BURST: [1.0, 3.0, 6.0],
    }


@pytest.mark.parametrize("mode", list(Mode))
def test_only_the_fault_window_changes(mode):
    y = inject(mode)
    assert (y[:500] == XS[:500]).all() and (y[700:] == XS[700:]).all()
    assert (y[500:700] != XS[500:700]).any()


@pytest.mark.parametrize("mode", list(Mode))
def test_the_same_seed_injects_the_same_fault(mode):
    assert (inject(mode) == inject(mode)).all()


def test_drift_ramps_to_k_times_scale():
    delta = inject(Mode.DRIFT, 5.0)[500:700] - XS[500:700]
    np.testing.assert_allclose(np.abs(delta), 5 * SCALE * np.arange(1, 201) / 200)
    assert len(set(np.sign(delta))) == 1


def test_frozen_holds_the_last_value_before_the_fault():
    assert (inject(Mode.FROZEN)[500:700] == XS[499]).all()


def test_stealth_stays_inside_static_limits():
    tight = (float(XS.min()), float(XS.max()))
    for seed in range(8):
        y = inject(Mode.STEALTH_BIAS, 2.0, static_limits=tight, seed=seed)
        assert tight[0] <= y[500:700].min() and y[500:700].max() <= tight[1]


def test_stealth_is_a_constant_offset_away_from_the_limits():
    delta = inject(Mode.STEALTH_BIAS, 0.5, static_limits=(-9, 9))[500:700] - XS[500:700]
    np.testing.assert_allclose(np.abs(delta), 0.5 * SCALE)


def test_replay_copies_an_earlier_window():
    y = inject(Mode.REPLAY, 0.0)
    assert any((y[500:700] == XS[s : s + 200]).all() for s in range(301))


def test_replay_adds_noise_of_the_given_size():
    lags = []
    for severity in (0.0, 0.2):
        y = inject(Mode.REPLAY, severity)
        lags.append(y[500:700])
    assert np.std(lags[1] - lags[0]) == pytest.approx(0.2 * SCALE, rel=0.2)


def test_replay_needs_200_frames_of_history():
    injector = Injector(Mode.REPLAY, 0.0, SCALE, LIMITS, np.random.default_rng(0))
    history = Ring(2048, dtype=np.float64)
    for x in XS[:199]:
        history.push(x)
    with pytest.raises(ValueError, match="history"):
        injector.apply(0.0, history)


def test_noise_burst_has_five_impulses():
    delta = inject(Mode.NOISE_BURST, 6.0)[500:700] - XS[500:700]
    assert np.std(delta) > 4 * SCALE
    # 3k x scale impulses stand out from noise of k x scale
    assert (np.abs(delta) > 2.6 * 6 * SCALE).sum() >= 4


def test_injector_reports_done_and_then_passes_values_through():
    injector = Injector(Mode.DRIFT, 2.0, SCALE, LIMITS, np.random.default_rng(0), duration=3)
    history = Ring(16, dtype=np.float64)
    history.push(0.0)
    for _ in range(3):
        assert not injector.done
        injector.apply(1.0, history)
    assert injector.done and injector.apply(1.0, history) == 1.0


def test_freezing_a_constant_is_a_noop():
    ones = np.ones(900)
    frozen = inject_array(ones, 500, Mode.FROZEN, scale=0.05)
    assert is_noop(ones[500:700], frozen[500:700], 0.05)


def test_noop_needs_fewer_than_five_percent_changed_frames():
    clean, injected = np.zeros(200), np.zeros(200)
    injected[:9] = 1.0
    assert is_noop(clean, injected, SCALE)
    injected[9] = 1.0
    assert not is_noop(clean, injected, SCALE)
    assert is_noop(clean, clean + 0.1 * SCALE, SCALE)  # "by more than 0.1 x scale"
