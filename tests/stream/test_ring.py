import numpy as np

from telemetry_engine.stream.ring import Ring


def test_wraps_in_order():
    r = Ring(4)
    for i in range(10):
        r.push(i)
    assert r.last(4).ravel().tolist() == [6, 7, 8, 9]


def test_memory_never_grows():
    r = Ring(2048)
    before = r.nbytes
    for i in range(10_000):
        r.push(i)
    assert r.nbytes == before and len(r) == 2048


def test_asking_for_more_than_stored_returns_what_there_is():
    r = Ring(8, width=2)
    r.push([1, 2])
    assert r.last(5).tolist() == [[1, 2]]
    assert r.last(0).shape == (0, 2)


def test_clear_empties_without_reallocating():
    r = Ring(4, dtype=np.float64)
    r.push(1.0)
    before = r.nbytes
    r.clear()
    assert len(r) == 0 and r.last(4).shape == (0, 1) and r.nbytes == before
