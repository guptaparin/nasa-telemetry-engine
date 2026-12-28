"""The committed record of what every raw file must contain."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


class ChecksumError(RuntimeError):
    """Bytes or values do not match the manifest."""


@dataclass(frozen=True)
class Entry:
    path: str  # path inside the Hugging Face repository
    size: int
    file_sha256: str
    array_sha256: str | None  # None for the label file

    def local(self, root: Path) -> Path:
        return root / self.path.removeprefix("data/")


@dataclass(frozen=True)
class Manifest:
    entries: list[Entry]

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Entry(**item) for item in doc["files"]])

    def save(self, path: Path, source: dict[str, str]) -> None:
        doc = {"source": source, "files": [asdict(e) for e in self.entries]}
        # "x" mode: an existing manifest is never overwritten.
        with open(path, "x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(doc, indent=1) + "\n")

    def entry(self, path: str) -> Entry:
        for item in self.entries:
            if item.path == path:
                return item
        raise KeyError(path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def ordered_columns(names: list[str]) -> list[str]:
    """`value` first, then `cmd_0..cmd_N` in numeric order."""
    commands = [n for n in names if re.fullmatch(r"cmd_\d+", n)]
    return ["value", *sorted(commands, key=lambda n: int(n.removeprefix("cmd_")))]


def read_stream(path: Path, suffix: str | None = None) -> np.ndarray:
    """Read one stream as a (frames, 1 + commands) float64 array.

    `suffix` names the format when the file name does not, as for `*.part`.
    """
    path = Path(path)
    if (suffix or path.suffix) == ".npy":
        with open(path, "rb") as handle:
            return np.load(handle, allow_pickle=False).astype(np.float64)
    table = pq.read_table(path)
    columns = ordered_columns(table.column_names)
    return np.column_stack([table.column(c).to_numpy() for c in columns]).astype(np.float64)
