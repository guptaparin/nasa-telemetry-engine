import numpy as np
import pytest
import torch

from telemetry_engine.data.channels import ChannelData
from telemetry_engine.data.scaling import Scaler
from telemetry_engine.train.fit import last_value_loss, mean_val_loss, train_model
from telemetry_engine.train.windows import columns


def ar_series(n=1500):  # a noisy second-order autoregression: a slowly varying oscillation
    rng = np.random.default_rng(20261228)
    x = np.zeros(n)
    for t in range(2, n):
        x[t] = 1.9 * x[t - 1] - 0.95 * x[t - 2] + rng.normal(0, 0.1)
    x /= x.std()
    chan = ChannelData("X-1", "SMAP", x, np.zeros((n, 1)), None, None, None, None)
    return [columns(chan, Scaler(0, 1))]


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_fit_reduces_loss_on_small_ar_series():
    _, history = train_model(ar_series(), cap=512, max_epochs=15, patience=15)
    assert history.train_loss[-1] < 0.5 * history.train_loss[0]


def test_same_seed_same_loss():
    a = train_model(ar_series(), cap=256, max_epochs=2, patience=5)[1]
    b = train_model(ar_series(), cap=256, max_epochs=2, patience=5)[1]
    assert a.train_loss == b.train_loss and a.val_loss == b.val_loss


def test_best_epoch_weights_are_kept():
    series = ar_series()
    model, history = train_model(series, cap=256, max_epochs=6, patience=2)
    assert history.val_loss[history.best_epoch] == min(history.val_loss)
    assert mean_val_loss(model, series) == pytest.approx(min(history.val_loss))


def test_stops_after_patience_epochs_without_improvement():
    _, history = train_model(ar_series(), cap=256, max_epochs=40, patience=1, lr=0.5)
    assert len(history.val_loss) == history.best_epoch + 2 < 40


def test_last_value_loss_is_huber_of_the_step():
    values = np.zeros(200, dtype=np.float32)
    values[190] = 3.0  # |error| 3 twice among the 40 validation frames: 2 * 2.5 / 40
    assert last_value_loss([(None, values)]) == pytest.approx(0.125)
