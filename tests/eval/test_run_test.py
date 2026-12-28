"""The evaluation script, on made-up scores and on dev channels only."""

import json

import numpy as np
import pytest

from telemetry_engine.data.split import Split, load_split
from telemetry_engine.eval import run_test
from telemetry_engine.eval.evaluate import VARIANTS
from telemetry_engine.eval.metrics import score_channel
from telemetry_engine.types import Interval


def channel(name, on, spacecraft="SMAP", flat=False, kinds=("point", "contextual")):
    alarm = np.zeros(1000, dtype=bool)
    for start, end in on:
        alarm[start : end + 1] = True
    truth = [Interval(100, 119), Interval(500, 519)]
    score = score_channel(alarm, alarm.astype(float), truth)
    return {
        "channel": name,
        "spacecraft": spacecraft,
        "flat": flat,
        "classes": list(kinds),
        "scores": dict.fromkeys(VARIANTS, score),
    }


RESULTS = [
    channel("A", [(105, 106)]),
    channel("B", [(0, 999)], spacecraft="MSL"),  # always on
    channel("C", [], flat=True),
]


@pytest.fixture(scope="module")
def report():
    return run_test.build_report(RESULTS)


def test_report_has_every_variant_with_intervals_and_breakdowns(report):
    assert list(report["variants"]) == list(VARIANTS)
    row = report["variants"]["static"]
    assert row["all"]["event_recall"] == pytest.approx(3 / 6)
    low, high = row["all"]["ci95"]["event_recall"]
    assert low <= 0.5 <= high
    assert set(row["breakdown"]) == {"SMAP", "MSL", "flat", "non_flat"}
    assert row["breakdown"]["MSL"]["event_recall"] == 1.0
    assert row["breakdown"]["flat"]["event_recall"] == 0.0


def test_point_and_contextual_events_are_counted_apart(report):
    classes = report["variants"]["static"]["by_class"]
    assert (classes["point"]["events"], classes["point"]["detected"]) == (3, 2)
    assert (classes["contextual"]["events"], classes["contextual"]["detected"]) == (3, 1)
    assert classes["point"]["recall"] == pytest.approx(2 / 3)


def test_budget_and_always_on_channels_are_reported(report):
    row = report["variants"]["l2"]
    assert row["budget_held"] == {"fa_per_1000": True, "duty": False}
    assert row["always_on_channels"] == ["B"] and row["events_in_always_on_channels"] == 2


def test_forecaster_is_compared_with_last_value_on_the_same_resamples(report):
    for precision in ("l3_fp32", "l3_int8"):
        diff = report["versus_last_value"][precision]["event_recall"]
        assert diff == {"difference": 0.0, "ci95": [0.0, 0.0]}


def test_point_adjusted_f1_appears_only_in_the_footnote(report):
    assert "inflated" in report["footnote_legacy_pa_f1"]["note"]
    for row in report["variants"].values():
        assert not any("pa_" in key for key in row["all"])


def test_dry_run_scores_dev_channels_and_logs_nothing(tmp_path, monkeypatch):
    split = load_split()
    monkeypatch.setattr(run_test, "load_split", lambda: Split(split.dev[:2], split.test))
    ledger = tmp_path / "runs.jsonl"
    monkeypatch.setattr(run_test, "LEDGER_PATH", ledger)
    out = run_test.main(["--dry-run"])
    doc = json.loads(out.read_text("utf-8"))
    assert doc["dry_run"] and doc["channels"] == split.dev[:2] and not ledger.exists()
    assert out.parent != run_test.RESULT_PATH.parent
    assert list(doc["variants"]) == list(VARIANTS)


def test_a_real_run_needs_a_served_model(monkeypatch):
    monkeypatch.setattr(run_test, "load_tuned", lambda: ({}, None))
    with pytest.raises(SystemExit, match="served"):
        run_test.main([])
