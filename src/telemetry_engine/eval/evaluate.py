"""The eight ablation rows and how one is run over a stream (design §4.5).

Tuning and the test evaluation both go through run_variant, which uses the same Engine class
as the live API; only the prediction source differs (precomputed here, ONNX live).
"""

import json
from pathlib import Path

import numpy as np

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.config import EngineConfig
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.engine import ChannelProfile, Engine
from telemetry_engine.layers.predictor import (
    PrecomputedPredictor,
    last_value_series,
    predict_series,
)
from telemetry_engine.types import Frame

ARTIFACTS = REPO_ROOT / "artifacts"
TUNED_PATH = ARTIFACTS / "tuned_config.json"
HYBRID = ("l1", "l2", "l3")
# variant -> (layers, predictor)
VARIANTS = {
    "static": (("static",), None),
    "l1": (("l1",), None),
    "l2": (("l2",), None),
    "last_value": (("l3",), "last_value"),
    "l3_fp32": (("l3",), "fp32"),
    "l3_int8": (("l3",), "int8"),
    "hybrid_fp32": (HYBRID, "fp32"),
    "hybrid_int8": (HYBRID, "int8"),
}
PREDICTORS = ("last_value", "fp32", "int8")


def model_path(spacecraft: str, predictor: str | None) -> Path | None:
    """The ONNX file of a predictor; None for last-value."""
    if predictor in (None, "last_value"):
        return None
    return ARTIFACTS / f"{spacecraft.lower()}_{predictor}.onnx"


def predictions(
    predictor: str, spacecraft: str, scaled: np.ndarray, cmds: np.ndarray
) -> np.ndarray:
    """One prediction per frame, NaN for the first 128."""
    if predictor == "last_value":
        return last_value_series(scaled)
    return predict_series(model_path(spacecraft, predictor), scaled, cmds)


def debounce(over: np.ndarray, k: int) -> np.ndarray:
    """True from the k-th consecutive frame at or over the limit, as in the engine."""
    over = np.asarray(over, dtype=bool)
    index = np.arange(len(over))
    last_quiet = np.maximum.accumulate(np.where(over, -1, index))
    return over & (index - last_quiet >= k)


def run_variant(
    config: EngineConfig,
    profile: ChannelProfile,
    values: np.ndarray,
    cmds: np.ndarray,
    preds: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """(alarm, fused score) per frame of a whole gapless stream."""
    detector = None
    if config.layers == ("static",):
        if "static" in config.margins:
            detector = StaticBaseline(profile, config.margins["static"])
    elif config.layers:
        predictor = PrecomputedPredictor(preds) if "l3" in config.layers else None
        detector = Engine(profile, config, predictor)

    alarm, fused = np.zeros(len(values), dtype=bool), np.zeros(len(values))
    if detector is not None:  # otherwise the variant is disabled and never alarms
        for i, (value, cmd) in enumerate(zip(values, cmds, strict=True)):
            verdict = detector.step(Frame(i, float(value), cmd))
            alarm[i], fused[i] = verdict.alarm, verdict.fused
    return alarm, fused


def load_tuned(path: Path = TUNED_PATH) -> tuple[dict[str, EngineConfig], str | None]:
    """The committed configuration of every variant, and the served model."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    configs = {name: EngineConfig.from_json(json.dumps(doc[name])) for name in VARIANTS}
    return configs, doc["served_model"]
