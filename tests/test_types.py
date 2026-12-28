from telemetry_engine.types import Interval


def test_interval_is_inclusive():
    assert Interval(5, 7).length == 3
    assert Interval(5, 7).overlaps(Interval(7, 9))
    assert not Interval(5, 7).overlaps(Interval(8, 9))
