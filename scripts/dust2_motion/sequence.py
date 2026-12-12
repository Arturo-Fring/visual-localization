"""Причинная проверка слабых поз. Состояние сбрасывается в начале прохода."""

from collections import deque

import numpy as np


class Confirm:
    def __init__(self, unit):
        self.limit = 0.02 * unit
        self.last = deque(maxlen=2)

    def accept(self, pose):
        x = np.array(pose["center"]) if pose["n"] else None
        keep = pose["n"] >= 20 or (
            x is not None
            and any(
                y is not None and np.linalg.norm(x - y) <= self.limit for y in self.last
            )
        )
        self.last.append(x)
        return bool(keep)
