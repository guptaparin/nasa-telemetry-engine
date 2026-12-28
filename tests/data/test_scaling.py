import json

import numpy as np

from telemetry_engine.data.channels import Access, labeled_channels, load_channel
from telemetry_engine.data.scaling import (
    SCALERS_PATH,
    Scaler,
    fit_scaler,
    is_flat,
    load_scalers,
)


def test_flat_channel_uses_floor():
    s = fit_scaler(np.ones(300))
    assert s.scale == 0.05 and np.isfinite(s.transform(np.array([1.0, 2.0]))).all()


def test_scale_is_iqr_based_when_wide_enough():
    s = fit_scaler(np.arange(101, dtype=float))
    assert s.center == 50.0
    assert np.isclose(s.scale, 50.0 / 1.349)


def test_scale_falls_back_to_std_when_iqr_collapses():
    train = np.concatenate([np.zeros(90), np.ones(10)])  # IQR 0, std 0.3
    assert np.isclose(fit_scaler(train).scale, 0.3)


def test_transform_is_not_clipped():
    assert Scaler(0.0, 0.05).transform(np.array([10.0]))[0] == 200.0


def test_is_flat_threshold():
    assert is_flat(np.ones(10))
    assert not is_flat(np.array([0.0, 1.0]))


def test_committed_scalers_match_train_data():
    saved = load_scalers()
    assert set(saved) == set(labeled_channels())
    for chan in saved:
        assert saved[chan] == fit_scaler(load_channel(chan, Access.TRAIN).train)
    assert json.loads(SCALERS_PATH.read_text(encoding="utf-8"))["floor"] == 0.05
