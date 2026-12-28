"""The only way to read the dataset. Enforces design §4.2.

Every read is checked against the manifest, so an altered or partial file is never used.
"""

import csv
import io
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from telemetry_engine.data.download import LABELS_PATH, MANIFEST_PATH, RAW_ROOT
from telemetry_engine.data.manifest import (
    ChecksumError,
    Entry,
    Manifest,
    array_sha256,
    file_sha256,
    read_stream,
)
from telemetry_engine.types import Interval

FETCH_COMMAND = "python -m telemetry_engine.data.download"


class AccessError(RuntimeError):
    """A caller asked for test-channel test data without the right to see it."""


class Access(Enum):
    TRAIN = "train"  # train streams of any channel
    DEV = "dev"  # plus test streams and labels of dev channels
    FINAL_EVAL = "final_eval"  # everything


@dataclass(frozen=True, eq=False)
class ChannelData:
    chan_id: str
    spacecraft: str
    train: np.ndarray
    train_cmd: np.ndarray
    test: np.ndarray | None
    test_cmd: np.ndarray | None
    events: list[Interval] | None
    classes: list[str] | None


@dataclass(frozen=True)
class ChannelLabels:
    """One channel's rows of the label file, with overlapping ranges merged."""

    spacecraft: str
    events: list[Interval]
    classes: list[str]
    test_length: int


def _locate(entry: Entry) -> Path:
    path = entry.local(RAW_ROOT)
    if not path.is_file() and entry.array_sha256 is not None:
        path = path.with_suffix(".npy")  # written by --source tranad
    if not path.is_file():
        raise FileNotFoundError(f"{entry.path} is missing. Run: {FETCH_COMMAND}")
    return path


def _verified_stream(split: str, chan_id: str) -> np.ndarray:
    entry = Manifest.load(MANIFEST_PATH).entry(f"data/{split}/{chan_id}.parquet")
    values = read_stream(_locate(entry))
    if array_sha256(values) != entry.array_sha256:
        raise ChecksumError(f"{entry.path} differs from the manifest. Run: {FETCH_COMMAND}")
    return values


def _merge(rows: list[tuple[Interval, str]]) -> list[tuple[Interval, str]]:
    merged: list[tuple[Interval, str]] = []
    for interval, kind in sorted(rows, key=lambda r: (r[0].start, r[0].end)):
        if merged and merged[-1][0].overlaps(interval):
            last, last_kind = merged[-1]
            merged[-1] = (Interval(last.start, max(last.end, interval.end)), last_kind)
        else:
            merged.append((interval, kind))
    return merged


def label_table() -> dict[str, ChannelLabels]:
    """Parse the label file. Reads no stream."""
    entry = Manifest.load(MANIFEST_PATH).entry(LABELS_PATH)
    path = _locate(entry)
    if file_sha256(path) != entry.file_sha256:
        raise ChecksumError(f"{entry.path} differs from the manifest. Run: {FETCH_COMMAND}")

    rows: dict[str, list[tuple[Interval, str]]] = {}
    info: dict[str, tuple[str, int]] = {}
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))):
        chan = row["chan_id"]
        numbers = [int(n) for n in row["anomaly_sequences"].replace("[", "").replace("]", "")
                   .split(",")]
        spans = [Interval(a, b) for a, b in zip(numbers[::2], numbers[1::2], strict=True)]
        kinds = [k.strip() for k in row["class"].strip("[]").split(",")]
        rows.setdefault(chan, []).extend(zip(spans, kinds, strict=True))
        info[chan] = (row["spacecraft"], int(row["num_values"]))

    table = {}
    for chan, pairs in rows.items():
        merged = _merge(pairs)
        table[chan] = ChannelLabels(
            spacecraft=info[chan][0],
            events=[interval for interval, _ in merged],
            classes=[kind for _, kind in merged],
            test_length=info[chan][1],
        )
    return table


def labeled_channels() -> list[str]:
    return sorted(label_table())


def load_channel(chan_id: str, access: Access) -> ChannelData:
    labels = label_table()[chan_id]  # KeyError for unlabeled channels such as T-10
    if access is Access.DEV:
        from telemetry_engine.data.split import load_split  # split imports this module

        if chan_id not in load_split().dev:
            raise AccessError(f"{chan_id} is a test channel; its test stream is not for tuning")

    train = _verified_stream("train", chan_id)
    test = events = classes = None
    if access is not Access.TRAIN:
        test = _verified_stream("test", chan_id)
        events, classes = list(labels.events), list(labels.classes)
    return ChannelData(
        chan_id=chan_id,
        spacecraft=labels.spacecraft,
        train=train[:, 0],
        train_cmd=train[:, 1:],
        test=None if test is None else test[:, 0],
        test_cmd=None if test is None else test[:, 1:],
        events=events,
        classes=classes,
    )


def check_present() -> int:
    """Raise unless every labeled channel's streams are on disk. Returns their number."""
    manifest = Manifest.load(MANIFEST_PATH)
    chans = labeled_channels()
    for chan in chans:
        for split in ("train", "test"):
            _locate(manifest.entry(f"data/{split}/{chan}.parquet"))
    return len(chans)
