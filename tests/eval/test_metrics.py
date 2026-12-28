import numpy as np
import pytest

from telemetry_engine.eval.metrics import (
    aggregate,
    average_precision,
    bootstrap_ci,
    pa_f1_legacy,
    range_f1,
    range_precision,
    range_recall,
    score_channel,
    to_events,
)
from telemetry_engine.types import Interval


def mask(on, n=100):
    out = np.zeros(n, dtype=bool)
    out[list(on)] = True
    return out


TRUTH = [Interval(10, 19), Interval(50, 59)]


def scored(on, truth=TRUTH, n=100):
    alarm = mask(on, n)
    return score_channel(alarm, alarm.astype(float), truth)


def test_event_counts():
    s = scored([12, 13, 80])
    assert (s.tp, s.fn, s.fp) == (1, 1, 1) and s.delays == [2]
    assert s.fa_per_1000 == pytest.approx(1000 / 80) and s.duty == pytest.approx(1 / 80)


def test_always_on_alarm_is_exposed():
    s = score_channel(np.ones(100, bool), np.ones(100), [Interval(10, 19)])
    assert s.duty == 1.0 and s.fp == 0  # one endless alarm is no false "event"
    assert range_precision([Interval(0, 99)], [Interval(10, 19)]) == pytest.approx(0.1)


def test_random_scores_match_prevalence():
    rng = np.random.default_rng(20261228)
    y = rng.random(200_000) < 0.1
    assert average_precision(rng.random(len(y)), y) == pytest.approx(y.mean(), abs=0.02)


def test_average_precision_by_hand():
    # ranked: hit, miss, hit -> (1/1 + 2/3) / 2
    y = np.array([1, 0, 1, 0], bool)
    assert average_precision(np.array([0.9, 0.8, 0.7, 0.1]), y) == pytest.approx(5 / 6)


def test_average_precision_treats_tied_scores_as_one_step():
    y = np.array([1, 0, 0, 0], bool)
    assert average_precision(np.zeros(4), y) == pytest.approx(0.25)
    assert average_precision(np.zeros(4), y[::-1]) == pytest.approx(0.25)


def test_gap_merging():
    assert to_events(mask([0, 11])) == [Interval(0, 11)]  # 10 quiet frames between
    assert len(to_events(mask([0, 12]))) == 2
    assert to_events(mask([])) == []


def test_range_scores_by_hand():
    truth = [Interval(0, 9)]
    pred = [Interval(0, 1), Interval(4, 5)]  # two pieces of one event: cardinality 1/2
    assert range_recall(pred, truth) == pytest.approx(0.5 * 0.4)
    assert range_precision(pred, truth) == pytest.approx(1.0)
    assert range_f1(pred, truth) == pytest.approx(2 * 0.2 / 1.2)
    assert range_f1([], truth) == 0.0


def test_one_alarm_over_two_events_is_penalised_for_precision():
    truth = [Interval(0, 9), Interval(20, 29)]
    pred = [Interval(0, 29)]
    assert range_recall(pred, truth) == 1.0
    assert range_precision(pred, truth) == pytest.approx(0.5 * 20 / 30)


def test_aggregate_pools_counts_and_averages_ap():
    a, b = scored([12, 13, 80]), scored([10, 50])
    got = aggregate([a, b])
    assert (got["tp"], got["fn"], got["fp"], got["events"], got["channels"]) == (3, 1, 1, 4, 2)
    assert got["event_recall"] == pytest.approx(0.75)
    assert got["event_precision"] == pytest.approx(0.75)
    assert got["event_f1"] == pytest.approx(0.75)
    assert got["fa_per_1000"] == pytest.approx(1000 / 160)
    assert got["duty"] == pytest.approx(1 / 160)
    assert got["pr_auc"] == pytest.approx((a.ap + b.ap) / 2)
    assert got["prevalence"] == pytest.approx(0.2)
    assert got["delay_median"] == 0 and got["delay_p90"] == pytest.approx(1.6)  # delays 2, 0, 0
    # range recall: each true event's share, over all four events
    assert got["range_recall"] == pytest.approx((0.2 + 0 + 0.1 + 0.1) / 4)


def test_silence_scores_zero_and_has_no_delay():
    got = aggregate([scored([])])
    assert got["event_recall"] == got["event_precision"] == got["event_f1"] == 0.0
    assert got["range_f1"] == 0.0 and got["delay_median"] is None


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    scores = [scored([12]), scored([12, 52]), scored([]), scored([52])]

    def recall(s):
        return aggregate(s)["event_recall"]

    low, high = bootstrap_ci(scores, recall)
    assert low <= recall(scores) <= high and low < high
    assert (low, high) == bootstrap_ci(scores, recall)


def test_bootstrap_of_identical_channels_is_a_point():
    scores = [scored([12])] * 5
    assert bootstrap_ci(scores, lambda s: aggregate(s)["event_recall"]) == (0.5, 0.5)


def test_legacy_point_adjusted_f1_inflates():
    s = scored([12])  # one frame credits the whole 10-frame event
    assert pa_f1_legacy([s]) == pytest.approx(2 * 10 / (2 * 10 + 0 + 10))
