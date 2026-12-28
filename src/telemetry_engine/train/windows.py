"""Turn one train stream into forecaster windows (design §5.4).

The window for the value at t covers times t-128 .. t-1. In the column for time i, channel 0
is the scaled value at i and the other channels are the commands at i + 1, so the newest
command column is the one that arrives in the same frame as the value to predict.
"""

from typing import Literal

import numpy as np

from telemetry_engine.data.channels import ChannelData
from telemetry_engine.data.scaling import Scaler

WINDOW = 128
CLIP = 10.0  # model inputs only; targets and residuals are not clipped
VAL_FRACTION = 0.2  # the last part of each train stream, for early stopping

Part = Literal["fit", "val"]


def target_indices(n: int, part: Part) -> np.ndarray:
    """Frames of an n-frame stream that are predicted in this part."""
    cut = int(n * (1 - VAL_FRACTION))
    return np.arange(WINDOW, cut) if part == "fit" else np.arange(max(cut, WINDOW), n)


def columns(chan: ChannelData, scaler: Scaler, clip: float | None = CLIP):
    """(1 + C, n - 1) input columns and the (n,) scaled values they predict."""
    values = scaler.transform(chan.train).astype(np.float32)
    inputs = values[:-1] if clip is None else np.clip(values[:-1], -clip, clip)
    frames = np.concatenate([inputs[None, :], chan.train_cmd[1:].T.astype(np.float32)])
    return frames, values


def gather(frames: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The (len(targets), 1 + C, 128) windows that predict those frames."""
    views = np.lib.stride_tricks.sliding_window_view(frames, WINDOW, axis=1)
    return np.ascontiguousarray(views[:, targets - WINDOW].transpose(1, 0, 2))


def make_windows(
    chan: ChannelData, scaler: Scaler, part: Part, clip: float | None = CLIP
) -> tuple[np.ndarray, np.ndarray]:
    frames, values = columns(chan, scaler, clip)
    targets = target_indices(len(values), part)
    return gather(frames, targets), values[targets]
