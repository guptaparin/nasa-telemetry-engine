import json

import numpy as np
import pytest

from telemetry_engine.data.channels import label_table
from telemetry_engine.data.split import Split, load_split
from telemetry_engine.faults import campaign
from telemetry_engine.faults.campaign import find_site, paired_detection, pick_onsets
from telemetry_engine.faults.inject import SEVERITIES, Mode
from telemetry_engine.types import Interval

CELLS = sum(len(levels) for levels in SEVERITIES.values())


def at(*frames, n=900):
    alarm = np.zeros(n, dtype=bool)
    alarm[list(frames)] = True
    return alarm


def test_alarm_also_present_in_clean_copy_does_not_count():
    assert paired_detection(clean=at(510), fault=at(510), onset=500, duration=200) is None


def test_first_new_alarm_counts():
    assert paired_detection(at(510), at(510, 530), 500, 200) == 30


def test_alarms_outside_the_fault_do_not_count():
    assert paired_detection(at(), at(499, 700), 500, 200) is None
    assert paired_detection(at(), at(699), 500, 200) == 199


def test_site_is_the_longest_label_free_run_trimmed_at_labels_only():
    events = [Interval(100, 199), Interval(1000, 1099)]
    assert find_site(1500, events) == Interval(225, 974)
    assert find_site(5000, events) == Interval(1125, 4124)  # capped at 3000 frames
    assert find_site(900, []) == Interval(0, 899)


def test_every_test_channel_has_a_site():
    table = label_table()
    lengths = {
        c: find_site(table[c].test_length, table[c].events).length for c in load_split().test
    }
    assert min(lengths.values()) >= 684, lengths


def test_onsets_leave_room_and_are_seeded():
    for mode in Mode:
        onsets = pick_onsets(1000, "A-1", mode, SEVERITIES[mode][0])
        assert len(onsets) == 3 and all(384 <= t <= 700 for t in onsets)
        assert onsets == pick_onsets(1000, "A-1", mode, SEVERITIES[mode][0])
    assert pick_onsets(684, "A-1", Mode.DRIFT, 2.0) == [384, 384, 384]
    assert pick_onsets(3000, "A-1", Mode.DRIFT, 2.0) != pick_onsets(3000, "A-2", Mode.DRIFT, 2.0)


def channel(name, hybrid, static, noop=False, flat=False, eligible=True):
    """One trial in every cell, detected after the given number of frames."""
    trials = [
        {
            "mode": mode.value,
            "severity": severity,
            "onset": 400,
            "noop": noop,
            "systems": {
                "hybrid": {"frames_to_detect": hybrid, "clean_alarm_share": 0.0},
                "static": {"frames_to_detect": static, "clean_alarm_share": 0.5},
            },
        }
        for mode, levels in SEVERITIES.items()
        for severity in levels
    ]
    return {
        "channel": name,
        "spacecraft": "SMAP",
        "flat": flat,
        "replay_eligible": eligible,
        "clean": {
            "hybrid": {"frames": 1000, "alarm_events": 1, "alarm_frames": 20},
            "static": {"frames": 1000, "alarm_events": 0, "alarm_frames": 0},
        },
        "trials": trials,
    }


@pytest.fixture(scope="module")
def report():
    return campaign.build_report(
        [
            channel("A", hybrid=10, static=None),
            channel("B", hybrid=30, static=5, flat=True, eligible=False),
            channel("C", hybrid=None, static=None, noop=True),
        ]
    )


def test_report_has_a_cell_for_every_mode_and_severity(report):
    assert len(report["cells"]) == CELLS
    cell = report["cells"][0]
    assert (cell["mode"], cell["severity"]) == ("drift", 2.0)
    assert (cell["trials"], cell["noop"], cell["scored"]) == (3, 1, 2)


def test_noop_injections_are_left_out_of_the_rate(report):
    hybrid = report["cells"][0]["hybrid"]
    assert (hybrid["detected"], hybrid["rate"]) == (2, 1.0)
    assert hybrid["delay_median"] == 20 and hybrid["delay_p90"] == 28
    static = report["cells"][0]["static"]
    assert (static["detected"], static["rate"], static["delay_median"]) == (1, 0.5, 5)
    assert static["clean_alarm_share"] == 0.5
    assert report["cells"][0]["hybrid_minus_static"]["difference"] == 0.5


def test_rates_have_intervals_and_breakdowns(report):
    cell = report["cells"][0]
    low, high = cell["static"]["rate_ci95"]
    assert low <= 0.5 <= high
    assert cell["static"]["flat"] == {"scored": 1, "rate": 1.0}
    assert cell["static"]["non_flat"] == {"scored": 1, "rate": 0.0}


def test_replay_cells_are_split_by_guard_eligibility(report):
    replay = [c for c in report["cells"] if c["mode"] == "replay"][0]
    assert replay["hybrid"]["replay_eligible"] == {"scored": 1, "rate": 1.0}
    assert replay["hybrid"]["replay_ineligible"] == {"scored": 1, "rate": 1.0}
    assert report["replay_guard"] == {"eligible": 2, "channels": 3}


def test_false_alarms_come_from_the_clean_copy(report):
    hybrid = report["false_alarms"]["hybrid"]
    assert hybrid["alarm_events"] == 3 and hybrid["frames"] == 3000
    assert hybrid["fa_per_1000"] == 1.0 and hybrid["duty"] == pytest.approx(0.02)
    assert report["false_alarms"]["static"]["fa_per_1000"] == 0.0


def test_a_cell_of_only_noops_has_no_rate():
    cell = campaign.build_report([channel("C", None, None, noop=True)])["cells"][0]
    assert cell["scored"] == 0 and cell["hybrid"]["rate"] is None
    assert cell["hybrid"]["rate_ci95"] is None and cell["hybrid"]["delay_median"] is None
    assert cell["hybrid_minus_static"] == {"difference": None, "ci95": None}


def shortest_dev_channel():
    table = label_table()
    return min(
        load_split().dev,
        key=lambda c: find_site(table[c].test_length, table[c].events).length,
    )


def test_dry_run_scores_dev_channels_and_logs_nothing(tmp_path, monkeypatch):
    split = load_split()
    chan = shortest_dev_channel()
    monkeypatch.setattr(campaign, "load_split", lambda: Split([chan], split.test))
    ledger = tmp_path / "runs.jsonl"
    monkeypatch.setattr(campaign, "LEDGER_PATH", ledger)
    out = campaign.main(["--dry-run"])
    doc = json.loads(out.read_text("utf-8"))
    assert doc["dry_run"] and doc["channels"] == [chan] and not ledger.exists()
    assert out.parent != campaign.RESULT_PATH.parent
    assert len(doc["cells"]) == CELLS and all(c["trials"] == 3 for c in doc["cells"])
    frozen = [c for c in doc["cells"] if c["mode"] == "frozen"][0]
    assert frozen["noop"] + frozen["scored"] == 3


def test_a_real_run_is_logged_before_anything_is_scored(tmp_path, monkeypatch):
    calls = []

    class Refuses:
        def __init__(self, path):
            pass

        def authorize(self, kind, config_sha, reason):
            calls.append((kind, reason))
            raise RuntimeError("refused")

    monkeypatch.setattr(campaign, "Ledger", Refuses)
    monkeypatch.setattr(campaign, "run_channel", lambda job: pytest.fail("scored before logging"))
    with pytest.raises(RuntimeError, match="refused"):
        campaign.main([])
    assert calls == [("campaign", None)]
