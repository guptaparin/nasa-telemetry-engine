import numpy as np

from telemetry_engine.layers.threshold import DynamicThreshold


def low_errors(n=600, seed=20261228):
    return np.abs(np.random.default_rng(seed).normal(0, 0.05, n))


def make(seed_errors=None, alpha=0.3, history=512, z_floor=3, eps_min=0.5):
    seeds = low_errors() if seed_errors is None else seed_errors
    return DynamicThreshold(alpha, history, z_floor, eps_min, seeds)


def test_zero_error_history_does_not_alarm():
    t = DynamicThreshold(0.3, 512, 3, 0.5, np.zeros(200))
    assert max(t.update(0.01) for _ in range(500)) < 1


def test_burst_alarms_quickly():
    t = make()
    errors = np.r_[low_errors(600, seed=1), np.full(50, 3.0)]
    first_alarm = next(i for i, e in enumerate(errors) if t.update(e) >= 1)
    assert 0 <= first_alarm - 600 <= 10


def test_long_anomaly_does_not_raise_its_own_limit():
    # the settings under which clipping (the earlier rule) grew the limit over 100-fold
    for history, z_floor in ((512, 6), (512, 12), (2048, 12)):
        t = make(history=history, z_floor=z_floor)
        for e in low_errors(100, seed=1):
            t.update(e)
        before = t.epsilon
        scores = [t.update(3.0) for _ in range(5000)]
        assert t.epsilon <= 1.5 * before
        assert min(scores[10:]) >= 1  # it is still an alarm 5,000 frames later
        for e in low_errors(600, seed=2):
            t.update(e)
        assert t.epsilon <= 1.5 * before


def test_current_frame_is_excluded():
    for phase in range(8):  # at, and between, the frames where epsilon is recomputed
        a, b = make(eps_min=0.01), make(eps_min=0.01)
        for e in low_errors(64 + phase, seed=1):
            a.update(e)
            b.update(e)
        a.update(9.0)
        b.update(0.01)
        assert a.epsilon == b.epsilon


def test_limit_adapts_to_the_error_level():
    calm, rough = make(low_errors(), eps_min=0.01), make(10 * low_errors(), eps_min=0.01)
    calm.update(0.0)
    rough.update(0.0)
    assert rough.epsilon > 5 * calm.epsilon


def test_score_is_the_smoothed_error_over_the_limit():
    t = make(np.zeros(100), alpha=0.5, eps_min=2)
    assert t.update(1.0) == 0.25 and t.update(1.0) == 0.375 and t.epsilon == 2


def test_no_history_falls_back_to_the_minimum():
    t = make(np.zeros(0), alpha=1.0, eps_min=0.5)
    assert t.update(1.0) == 2.0 and t.epsilon == 0.5


def test_constant_history_has_a_finite_limit():
    t = make(np.full(300, 0.1), eps_min=0.01)
    score = t.update(0.1)
    assert np.isfinite(t.epsilon) and 0.09 < t.epsilon < 0.11 and np.isfinite(score)


def test_memory_is_fixed():
    t = make(history=512)
    before = t.nbytes
    for e in low_errors(2000, seed=3):
        t.update(e)
    assert t.nbytes == before > 0
