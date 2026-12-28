"""Next-value predictors. Runtime code: ONNX Runtime and NumPy only (design §5.4).

All of them take and return scaled values. To predict the value at t, `values` holds times
t-128 .. t-1 and `cmds[k]` is the command row one step after `values[k]`, so the last row is
the one that arrived with frame t.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

WINDOW = 128
CLIP = 10.0  # model inputs only; targets and residuals are not clipped
BATCH = 1024


def _session(path: Path, intra_threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class OrtPredictor:
    def __init__(self, path: Path, intra_threads: int = 1):
        self._session = _session(path, intra_threads)
        self._input = self._session.get_inputs()[0].name

    def run(self, windows: np.ndarray) -> np.ndarray:
        """(batch, 1 + C, 128) float32 windows, already clipped, to (batch,) predictions."""
        return self._session.run(None, {self._input: windows})[0][:, 0]

    def predict(self, values: np.ndarray, cmds: np.ndarray) -> float:
        x = np.empty((1, 1 + cmds.shape[1], WINDOW), dtype=np.float32)
        x[0, 0] = np.clip(np.ravel(values), -CLIP, CLIP)
        x[0, 1:] = cmds.T
        return float(self.run(x)[0])


class PrecomputedPredictor:
    """Replays a predict_series result. Valid for one gapless pass over that stream."""

    def __init__(self, preds: np.ndarray):
        self._preds = preds
        self._next = WINDOW  # the first frame that has a prediction

    def predict(self, values: np.ndarray, cmds: np.ndarray) -> float:
        pred = float(self._preds[self._next])
        self._next += 1
        return pred


class LastValuePredictor:
    def predict(self, values: np.ndarray, cmds: np.ndarray) -> float:
        return float(np.ravel(values)[-1])


def last_value_series(values: np.ndarray) -> np.ndarray:
    """LastValuePredictor over a whole stream, NaN for the first 128 like predict_series."""
    values = np.asarray(values, dtype=np.float32)
    preds = np.full(len(values), np.nan)
    preds[WINDOW:] = values[WINDOW - 1 : -1]
    return preds


def predict_series(path: Path, values: np.ndarray, cmds: np.ndarray) -> np.ndarray:
    """One prediction per frame of a whole stream, NaN for the first 128."""
    preds = np.full(len(values), np.nan)
    if len(values) <= WINDOW:
        return preds
    values = np.asarray(values, dtype=np.float32)
    inputs = np.clip(values[:-1], -CLIP, CLIP)
    frames = np.concatenate([inputs[None, :], np.asarray(cmds, dtype=np.float32)[1:].T])
    views = np.lib.stride_tricks.sliding_window_view(frames, WINDOW, axis=1)
    model = OrtPredictor(path)
    for start in range(0, len(values) - WINDOW, BATCH):
        batch = np.ascontiguousarray(views[:, start : start + BATCH].transpose(1, 0, 2))
        out = model.run(batch)
        preds[WINDOW + start : WINDOW + start + len(out)] = out
    return preds
