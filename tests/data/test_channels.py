"""Loader and access control. These read the real, downloaded dataset."""

import shutil
from pathlib import Path

import pytest

import telemetry_engine
from telemetry_engine.data import channels
from telemetry_engine.data.channels import Access, AccessError, labeled_channels, load_channel
from telemetry_engine.data.manifest import ChecksumError
from telemetry_engine.data.split import load_split
from telemetry_engine.types import Interval

PACKAGE = Path(telemetry_engine.__file__).parent


def modules_mentioning(word: str) -> set[str]:
    return {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if word in path.read_text(encoding="utf-8")
    }


@pytest.fixture
def a_test_channel():
    return load_split().test[0]


def test_dataset_facts():
    chans = labeled_channels()
    assert len(chans) == 81 and "T-10" not in chans
    d = [load_channel(c, Access.FINAL_EVAL) for c in chans]
    assert sum(len(x.events) for x in d) == 104
    assert sum(len(x.train) for x in d) == 196_321
    assert sum(len(x.test) for x in d) == 509_555
    assert min(e.start for x in d for e in x.events) >= 128
    assert all(len(x.classes) == len(x.events) for x in d)
    assert {x.train_cmd.shape[1] for x in d if x.spacecraft == "SMAP"} == {24}
    assert {x.train_cmd.shape[1] for x in d if x.spacecraft == "MSL"} == {54}


def test_label_file_lengths_match_the_test_streams():
    # The audit reports test frame counts from the label file, never from test streams.
    table = channels.label_table()
    for chan in labeled_channels():
        assert table[chan].test_length == len(load_channel(chan, Access.FINAL_EVAL).test)


def test_p2_ranges_are_merged():
    assert load_channel("P-2", Access.FINAL_EVAL).events == [Interval(5300, 6575)]


def test_train_access_exposes_nothing_from_the_test_side():
    data = load_channel("P-1", Access.TRAIN)
    assert data.train.ndim == 1 and len(data.train) == len(data.train_cmd)
    assert (data.test, data.test_cmd, data.events, data.classes) == (None, None, None, None)


def test_unlabeled_channel_is_rejected():
    with pytest.raises(KeyError):
        load_channel("T-10", Access.TRAIN)


def test_altered_raw_file_is_never_used(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    shutil.copytree(channels.RAW_ROOT, root)
    shutil.copyfile(root / "train" / "A-1.parquet", root / "train" / "P-1.parquet")
    monkeypatch.setattr(channels, "RAW_ROOT", root)
    with pytest.raises(ChecksumError):
        load_channel("P-1", Access.TRAIN)


def test_missing_data_names_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(channels, "RAW_ROOT", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="telemetry_engine.data.download"):
        load_channel("P-1", Access.TRAIN)


def test_final_eval_is_used_only_where_allowed():
    assert modules_mentioning("FINAL_EVAL") <= {
        "data/channels.py",
        "eval/run_test.py",
        "faults/campaign.py",
        "api/app.py",
        "api/sessions.py",
    }


def test_dev_access_rejects_test_channel(a_test_channel):
    with pytest.raises(AccessError):
        load_channel(a_test_channel, Access.DEV)


def test_dev_access_reads_a_dev_channel():
    data = load_channel(load_split().dev[0], Access.DEV)
    assert data.test is not None and data.events
