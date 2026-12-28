"""Per-channel scaling, fitted on train only (design §5)."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from telemetry_engine.data.channels import Access, labeled_channels, load_channel
from telemetry_engine.data.download import REPO_ROOT

SCALERS_PATH = REPO_ROOT / "artifacts" / "scalers.json"
FLOOR = 0.05
FLAT_STD = 0.01


@dataclass(frozen=True)
class Scaler:
    center: float
    scale: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.center) / self.scale


def fit_scaler(train: np.ndarray) -> Scaler:
    q25, q75 = np.percentile(train, [25, 75])
    scale = float(q75 - q25) / 1.349
    if scale <= FLOOR:
        scale = float(np.std(train))
    if scale <= FLOOR:
        scale = FLOOR
    return Scaler(center=float(np.median(train)), scale=scale)


def is_flat(train: np.ndarray) -> bool:
    return bool(np.std(train) < FLAT_STD)


def load_scalers() -> dict[str, Scaler]:
    doc = json.loads(SCALERS_PATH.read_text(encoding="utf-8"))
    return {chan: Scaler(**values) for chan, values in doc["channels"].items()}


def main() -> None:
    scalers = {
        chan: asdict(fit_scaler(load_channel(chan, Access.TRAIN).train))
        for chan in labeled_channels()
    }
    SCALERS_PATH.parent.mkdir(exist_ok=True)
    doc = {"floor": FLOOR, "channels": scalers}
    Path(SCALERS_PATH).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(scalers)} scalers to {SCALERS_PATH}")


if __name__ == "__main__":
    main()
