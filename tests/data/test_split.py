import hashlib
import json

import pytest

from telemetry_engine.data import split
from telemetry_engine.data.channels import Access, label_table, load_channel
from telemetry_engine.data.scaling import is_flat
from telemetry_engine.data.split import build_split, load_split, write_split


def stratum_counts(chans):
    table = label_table()
    counts = {}
    for chan in chans:
        key = (table[chan].spacecraft, is_flat(load_channel(chan, Access.TRAIN).train))
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_split_counts():
    s = load_split()
    assert (len(s.dev), len(s.test)) == (24, 57) and not set(s.dev) & set(s.test)
    assert stratum_counts(s.dev) == {
        ("SMAP", False): 11,
        ("SMAP", True): 5,
        ("MSL", False): 6,
        ("MSL", True): 2,
    }


def test_split_matches_rule():
    assert build_split() == load_split()


def test_dev_is_the_lowest_hashes_in_each_stratum():
    def rank(chan):
        return hashlib.sha256(f"telemetry-split-v1:{chan}".encode()).hexdigest()

    s = load_split()
    table = label_table()
    stratum = {
        c: (table[c].spacecraft, is_flat(load_channel(c, Access.TRAIN).train))
        for c in s.dev + s.test
    }
    for key in set(stratum.values()):
        assert max(rank(c) for c in s.dev if stratum[c] == key) < min(
            rank(c) for c in s.test if stratum[c] == key
        )


def test_writer_refuses_to_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "split.json"
    monkeypatch.setattr(split, "SPLIT_PATH", path)
    write_split()
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_split()
    assert path.read_bytes() == before
    assert json.loads(before)["salt"] == "telemetry-split-v1"
