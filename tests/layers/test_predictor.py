import subprocess
import sys

import numpy as np
import pytest
import torch

from telemetry_engine.layers.predictor import (
    LastValuePredictor,
    OrtPredictor,
    PrecomputedPredictor,
    predict_series,
)
from telemetry_engine.train.export import export_model, quantize_model
from telemetry_engine.train.model import TCN

N_CMD = 3


def stream(n=400):
    rng = np.random.default_rng(20261228)
    values = rng.normal(0, 1, n).astype(np.float32)
    values[200] = 40.0  # past the input clip
    cmds = (rng.random((n, N_CMD)) < 0.1).astype(np.float32)
    return values, cmds


def windows(values, cmds):
    """Straight from the definition: value at i beside the commands at i + 1."""
    rows = []
    for t in range(128, len(values)):
        value = np.clip(values[t - 128 : t], -10, 10)
        rows.append(np.vstack([value, cmds[t - 127 : t + 1].T]))
    return np.stack(rows).astype(np.float32)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(20261228)
    return TCN(N_CMD).eval()


@pytest.fixture(scope="module")
def fp32(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("onnx") / "fp32.onnx"
    export_model(model, path)
    return path


def test_export_is_one_file(fp32):
    assert [p.name for p in fp32.parent.glob("fp32*")] == ["fp32.onnx"]


def test_fp32_matches_torch(model, fp32):
    values, cmds = stream()
    with torch.no_grad():
        torch_out = model(torch.from_numpy(windows(values, cmds)))[:, 0].numpy()
    ort_out = predict_series(fp32, values, cmds)
    assert np.isnan(ort_out[:128]).all()
    assert np.abs(torch_out - ort_out[128:]).max() < 1e-4


def test_batched_equals_streaming(fp32):
    values, cmds = stream()
    batched = predict_series(fp32, values, cmds)
    predictor = OrtPredictor(fp32)
    streamed = [
        predictor.predict(values[t - 128 : t], cmds[t - 127 : t + 1]) for t in range(128, 400)
    ]
    np.testing.assert_allclose(batched[128:], streamed, atol=1e-5)


def test_int8_model_runs_and_is_a_different_smaller_file(fp32, tmp_path):
    values, cmds = stream()
    int8 = tmp_path / "int8.onnx"
    quantize_model(fp32, int8, windows(values, cmds))
    out = predict_series(int8, values, cmds)
    assert np.isfinite(out[128:]).all()
    assert int8.stat().st_size < fp32.stat().st_size


def test_last_value_predictor_returns_the_unclipped_previous_value():
    values, cmds = stream()
    assert LastValuePredictor().predict(values[73:201], cmds[74:202]) == 40.0


def test_precomputed_predictor_replays_from_the_end_of_warmup():
    preds = np.r_[np.full(128, np.nan), 1.0, 2.0]
    predictor = PrecomputedPredictor(preds)
    assert [predictor.predict(None, None), predictor.predict(None, None)] == [1.0, 2.0]
    with pytest.raises(IndexError):
        predictor.predict(None, None)


def test_runtime_does_not_import_torch():
    code = (
        "import sys, telemetry_engine.engine, telemetry_engine.layers.predictor; "
        "sys.exit('torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
