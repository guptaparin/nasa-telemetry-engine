"""Export the trained forecasters to ONNX FP32, then quantize to INT8 (design §5.4).

    python -m telemetry_engine.train.export   # both spacecraft, writes results/onnx_export.json

Calibration windows and the comparison use train streams only.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.layers.predictor import OrtPredictor
from telemetry_engine.train.fit import (
    ARTIFACTS,
    SEED,
    SPACECRAFT,
    Series,
    load_series,
)
from telemetry_engine.train.model import TCN
from telemetry_engine.train.windows import WINDOW, gather, target_indices

EXPORT_PATH = REPO_ROOT / "results" / "onnx_export.json"
CALIBRATION_WINDOWS = 512
OPSET = 18


def model_path(spacecraft: str, precision: str) -> Path:
    return ARTIFACTS / f"{spacecraft.lower()}_{precision}.onnx"


def export_model(model: TCN, path: Path) -> None:
    """One self-contained file with a dynamic batch size."""
    n_in = model.inlet.in_channels
    torch.onnx.export(
        model.eval(),
        (torch.zeros(2, n_in, WINDOW),),
        str(path),
        input_names=["window"],
        output_names=["next"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        opset_version=OPSET,
        external_data=False,
        dynamo=True,
        verbose=False,
    )


class _Reader(CalibrationDataReader):
    def __init__(self, windows: np.ndarray, batch: int = 32):
        self._batches = iter(
            {"window": windows[i : i + batch]} for i in range(0, len(windows), batch)
        )

    def get_next(self):
        return next(self._batches, None)


def quantize_model(fp32: Path, int8: Path, windows: np.ndarray) -> None:
    """Static QDQ quantization with per-channel weights."""
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32), str(prepared))
        quantize_static(
            str(prepared),
            str(int8),
            _Reader(windows),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
        )


def calibration_windows(series: Series, n: int = CALIBRATION_WINDOWS) -> np.ndarray:
    """The same number from every channel's fit part, as nearly as n divides."""
    rng = np.random.default_rng(SEED)
    picked = []
    for i, (frames, values) in enumerate(series):
        targets = target_indices(len(values), "fit")
        share = n // len(series) + (i < n % len(series))
        picked.append(gather(frames, rng.choice(targets, min(share, len(targets)), replace=False)))
    return np.concatenate(picked)


def export_fp32(spacecraft: str, n_cmd: int) -> Path:
    model = TCN(n_cmd)
    weights = ARTIFACTS / f"{spacecraft.lower()}.pt"
    model.load_state_dict(torch.load(weights, weights_only=True))
    path = model_path(spacecraft, "fp32")
    export_model(model, path)
    return path


def quantize_int8(spacecraft: str, series: Series) -> Path:
    path = model_path(spacecraft, "int8")
    quantize_model(model_path(spacecraft, "fp32"), path, calibration_windows(series))
    return path


def _run(model: OrtPredictor, windows: np.ndarray) -> np.ndarray:
    return np.concatenate([model.run(windows[i : i + 1024]) for i in range(0, len(windows), 1024)])


def _huber(error: np.ndarray) -> float:
    a = np.abs(error)
    return float(np.where(a <= 1, 0.5 * a**2, a - 0.5).mean())


def compare(spacecraft: str, series: Series) -> dict:
    """FP32 against torch and INT8 against FP32, on every validation window."""
    model = TCN(series[0][0].shape[0] - 1)
    model.load_state_dict(torch.load(ARTIFACTS / f"{spacecraft.lower()}.pt", weights_only=True))
    model.eval()
    fp32_path, int8_path = model_path(spacecraft, "fp32"), model_path(spacecraft, "int8")
    fp32, int8 = OrtPredictor(fp32_path), OrtPredictor(int8_path)

    torch_out, fp32_out, int8_out, true = [], [], [], []
    for frames, values in series:
        targets = target_indices(len(values), "val")
        windows = gather(frames, targets)
        with torch.no_grad():
            torch_out.append(model(torch.from_numpy(windows))[:, 0].numpy())
        fp32_out.append(_run(fp32, windows))
        int8_out.append(_run(int8, windows))
        true.append(values[targets])
    torch_out, fp32_out, int8_out, true = map(
        np.concatenate, (torch_out, fp32_out, int8_out, true)
    )
    diff = np.abs(int8_out - fp32_out)
    return {
        "val_windows": len(true),
        "calibration_windows": CALIBRATION_WINDOWS,
        "fp32_vs_torch_max_abs": float(np.abs(fp32_out - torch_out).max()),
        "int8_vs_fp32_abs": {
            "mean": float(diff.mean()),
            "p99": float(np.percentile(diff, 99)),
            "max": float(diff.max()),
        },
        "fp32_val_huber": _huber(fp32_out - true),
        "int8_val_huber": _huber(int8_out - true),
        "fp32_file_kb": fp32_path.stat().st_size / 1024,
        "int8_file_kb": int8_path.stat().st_size / 1024,
    }


def main() -> None:
    doc = {}
    for spacecraft in SPACECRAFT:
        series = load_series(spacecraft)
        export_fp32(spacecraft, series[0][0].shape[0] - 1)
        quantize_int8(spacecraft, series)
        doc[spacecraft.lower()] = compare(spacecraft, series)
        print(spacecraft, json.dumps(doc[spacecraft.lower()]))
    EXPORT_PATH.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
