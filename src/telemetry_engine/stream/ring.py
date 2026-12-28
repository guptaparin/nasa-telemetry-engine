"""A fixed-size history buffer. All memory is allocated once (design §5)."""

import numpy as np


class Ring:
    """Every row is written twice, so the newest n rows are always one contiguous slice."""

    def __init__(self, capacity: int, width: int = 1, dtype=np.float32):
        self.capacity = capacity
        self._data = np.zeros((2 * capacity, width), dtype=dtype)
        self._next = 0
        self._size = 0

    def push(self, row) -> None:
        self._data[self._next] = row
        self._data[self._next + self.capacity] = row
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def last(self, n: int) -> np.ndarray:
        """Up to n newest rows, oldest first. A view: it changes on the next push."""
        n = min(n, self._size)
        end = self._next + self.capacity
        return self._data[end - n : end]

    def __len__(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    def clear(self) -> None:
        self._next = 0
        self._size = 0
