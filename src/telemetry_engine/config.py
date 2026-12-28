"""The tunable settings of an engine, with a stable hash for the run ledger."""

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EngineConfig:
    margins: dict[str, float]  # L1 guard -> margin; a missing guard is disabled
    l2: dict[str, float]  # ewma, level_limit, roll_limit
    l3: dict[str, float]  # filled in with the forecaster
    debounce: int
    layers: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "EngineConfig":
        doc = json.loads(text)
        return cls(**doc | {"layers": tuple(doc["layers"])})

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()
