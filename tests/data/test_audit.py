import json

from telemetry_engine.data.audit import AUDIT_PATH, build_audit, longest_free_run
from telemetry_engine.types import Interval


def test_longest_free_run_counts_edges_and_gaps():
    assert longest_free_run([Interval(10, 19)], 100) == 80  # after the event
    assert longest_free_run([Interval(90, 99)], 100) == 90  # before it
    assert longest_free_run([Interval(0, 9), Interval(60, 99)], 100) == 50  # between
    assert longest_free_run([], 7) == 7


def test_committed_audit_matches_the_data():
    assert json.loads(AUDIT_PATH.read_text(encoding="utf-8")) == build_audit()
