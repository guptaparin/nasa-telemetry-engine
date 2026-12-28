"""The frozen dev/test split (design §4.1). No label information decides membership."""

import hashlib
import json
from dataclasses import dataclass

from telemetry_engine.data.channels import Access, label_table, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import is_flat

SPLIT_PATH = REPO_ROOT / "data" / "split.json"
SALT = "telemetry-split-v1"
# (spacecraft, flat train) -> (channels in the stratum, of which dev)
STRATA = {
    ("SMAP", False): (37, 11),
    ("SMAP", True): (17, 5),
    ("MSL", False): (20, 6),
    ("MSL", True): (7, 2),
}


@dataclass(frozen=True)
class Split:
    dev: list[str]
    test: list[str]


def build_split() -> Split:
    """Apply the rule. Only the spacecraft column of the label file and train streams are used."""
    groups: dict[tuple[str, bool], list[str]] = {key: [] for key in STRATA}
    for chan, labels in label_table().items():
        flat = is_flat(load_channel(chan, Access.TRAIN).train)
        groups[(labels.spacecraft, flat)].append(chan)

    dev: list[str] = []
    test: list[str] = []
    for key, (size, take) in STRATA.items():
        members = sorted(
            groups[key], key=lambda c: hashlib.sha256(f"{SALT}:{c}".encode()).hexdigest()
        )
        if len(members) != size:
            raise ValueError(f"stratum {key} has {len(members)} channels, design says {size}")
        dev += members[:take]
        test += members[take:]
    return Split(sorted(dev), sorted(test))


def load_split() -> Split:
    doc = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    return Split(doc["dev"], doc["test"])


def write_split() -> None:
    """Write the split once. An existing file is never overwritten."""
    split = build_split()
    doc = {"salt": SALT, "dev": split.dev, "test": split.test}
    with open(SPLIT_PATH, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, indent=1) + "\n")


def main() -> None:
    write_split()
    split = load_split()
    print(f"wrote {len(split.dev)} dev and {len(split.test)} test channels to {SPLIT_PATH}")


if __name__ == "__main__":
    main()
