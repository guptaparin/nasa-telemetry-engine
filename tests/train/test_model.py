import numpy as np
import torch

from telemetry_engine.data.channels import ChannelData
from telemetry_engine.data.scaling import Scaler
from telemetry_engine.train.model import TCN, n_params
from telemetry_engine.train.windows import make_windows, target_indices


def ramp_channel(n=400, step=1.0):
    ramp = np.arange(n) * step
    return ChannelData("X-1", "SMAP", ramp, ramp[:, None].copy(), None, None, None, None)


def test_window_alignment():  # value = t, cmd_0 = t
    X, y = make_windows(ramp_channel(), Scaler(0, 1), "fit", clip=None)
    assert X.dtype == np.float32 and y.dtype == np.float32
    assert X.shape[1:] == (2, 128) and len(X) == len(y)
    assert X[0, 0, -1] == y[0] - 1 and X[0, 1, -1] == y[0]
    assert y[0] == 128 and X[0, 0, 0] == 0 and X[0, 1, 0] == 1
    assert (X[:, 1] == X[:, 0] + 1).all() and (X[:, 0, -1] == y - 1).all()


def test_inputs_are_clipped_and_targets_are_not():
    X, y = make_windows(ramp_channel(), Scaler(0, 1), "val")
    assert X[:, 0].max() == 10 and y.max() == 399  # commands are 0/1 flags, left as they are


def test_val_targets_come_after_fit_targets():
    fit, val = target_indices(400, "fit"), target_indices(400, "val")
    assert max(fit) < min(val)
    assert (min(fit), max(fit), min(val), max(val)) == (128, 319, 320, 399)


def test_param_count():
    assert n_params(TCN(24)) == 31_905 and n_params(TCN(54)) == 32_865


def test_output_sees_exactly_the_last_125_frames():
    torch.manual_seed(20261228)
    x = torch.randn(1, 3, 128, requires_grad=True)
    out = TCN(2)(x)
    assert out.shape == (1, 1)
    out.sum().backward()
    seen = x.grad.abs().sum(dim=(0, 1))
    assert (seen[:3] == 0).all() and seen[3] > 0 and seen[-1] > 0
