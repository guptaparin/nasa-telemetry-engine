"""Re-derive the design §2 dataset facts from the downloaded files.

Reads train streams and the label file only. No test stream is opened.
"""

import csv
import json

import numpy as np

from telemetry_engine.data.channels import Access, label_table, load_channel
from telemetry_engine.data.download import LABELS_PATH, RAW_ROOT, REPO_ROOT
from telemetry_engine.data.manifest import file_sha256
from telemetry_engine.data.scaling import is_flat
from telemetry_engine.types import Interval

AUDIT_PATH = REPO_ROOT / "results" / "data_audit.json"


def longest_free_run(events: list[Interval], length: int) -> int:
    longest = cursor = 0
    for event in sorted(events, key=lambda e: e.start):
        longest = max(longest, event.start - cursor)
        cursor = max(cursor, event.end + 1)
    return max(longest, length - cursor)


def _by_spacecraft(table: dict, value) -> dict[str, int]:
    totals: dict[str, int] = {}
    for chan, labels in table.items():
        totals[labels.spacecraft] = totals.get(labels.spacecraft, 0) + value(chan)
    return dict(sorted(totals.items()))


def build_audit() -> dict:
    table = label_table()  # verifies the label file against the manifest
    with open(RAW_ROOT / LABELS_PATH, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row_chans = [row["chan_id"] for row in rows]
    train = {chan: load_channel(chan, Access.TRAIN) for chan in sorted(table)}

    flat = [c for c in train if is_flat(train[c].train)]
    constant = [c for c in flat if np.ptp(train[c].train) == 0]
    lengths = [e.length for labels in table.values() for e in labels.events]
    free = {c: longest_free_run(table[c].events, table[c].test_length) for c in table}
    peak = max(train, key=lambda c: np.abs(train[c].train).max())
    shortest = sorted(train, key=lambda c: (len(train[c].train), c))[:3]

    return {
        "labels_sha256": file_sha256(RAW_ROOT / LABELS_PATH),
        "label_rows": len(rows),
        "labeled_channels": len(table),
        "labeled_channels_by_spacecraft": _by_spacecraft(table, lambda c: 1),
        "duplicate_label_channels": {
            chan: {
                "raw": [row["anomaly_sequences"] for row in rows if row["chan_id"] == chan],
                "merged": [[e.start, e.end] for e in table[chan].events],
            }
            for chan in sorted({c for c in row_chans if row_chans.count(c) > 1})
        },
        "t10_in_label_file": "T-10" in table,
        "events": len(lengths),
        "events_by_spacecraft": _by_spacecraft(table, lambda c: len(table[c].events)),
        "event_length_min": min(lengths),
        "event_length_max": max(lengths),
        "earliest_event_start": min(e.start for v in table.values() for e in v.events),
        "train_frames": sum(len(d.train) for d in train.values()),
        "test_frames": sum(labels.test_length for labels in table.values()),
        "test_frames_source": "label file num_values",
        "command_columns": {
            name: sorted({d.train_cmd.shape[1] for d in train.values() if d.spacecraft == name})
            for name in ("MSL", "SMAP")
        },
        "shortest_train": {c: len(train[c].train) for c in shortest},
        "flat_train_channels": len(flat),
        "flat_constant": len(constant),
        "flat_near_constant": len(flat) - len(constant),
        "flat_by_spacecraft": _by_spacecraft(table, lambda c: int(c in flat)),
        "flat_channels": flat,
        "train_abs_max": {"channel": peak, "value": float(np.abs(train[peak].train).max())},
        "longest_label_free_test_run_under_1000": {
            c: n for c, n in sorted(free.items(), key=lambda kv: (kv[1], kv[0])) if n < 1000
        },
    }


def main() -> None:
    audit = build_audit()
    AUDIT_PATH.parent.mkdir(exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
