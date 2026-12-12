"""Контроль с одинаковым сроком действия перехода и резервом без самоподтверждения."""

import numpy as np
from tracker import MAX_AGE, MAX_STEP, Tracker, position

MODES = (
    "single",
    "speed",
    "graph",
    "short",
    "g",
    "gsvp",
    "veto_graph",
    "veto_short",
    "anchored",
    "cold",
)


class Causal:
    def __init__(self, model, groups, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.model = model
        self.mode = mode
        self.reference = (
            Tracker(model, mode)
            if mode in ("single", "speed", "graph", "cold")
            else None
        )
        self.edges = model.transition
        if mode in ("g", "gsvp"):
            g = groups[mode]
            adj = np.eye(max(g) + 1, dtype=bool)
            a, b = np.nonzero(model.transition)
            adj[g[a], g[b]] = True
            self.edges = adj[g[:, None], g]
        self.reset()

    def reset(self):
        if self.reference:
            self.reference.reset()
        self.age = self.elapsed = 0
        self.last = self.anchor = None
        self.source = None

    def step(self, base, extra=None):
        row = base if base["n"] else extra
        if self.reference:
            xy = self.reference.step(row)
            self.age = self.reference.age
            if xy is not None and not self.age:
                self.source = "base" if base["n"] else "reserve"
            return xy
        xy = position(self.model, row)
        self.age += 1
        self.elapsed += 1
        anchored = self.mode == "anchored"
        if self.age > MAX_AGE or (anchored and self.elapsed > MAX_AGE):
            self.last = None
            self.anchor = None
        if xy is None:
            return self.last
        # Дополнительное измерение никогда не продлевает срок базового подтверждения.
        if (
            anchored
            and not base["n"]
            and (
                self.anchor is None
                or np.linalg.norm(xy - self.anchor) > MAX_STEP * self.elapsed
            )
        ):
            return None
        if self.last is not None and self.age == 1:
            if self.mode in ("short", "veto_short", "anchored"):
                valid = np.linalg.norm(xy - self.last) <= MAX_STEP
            else:
                valid = self.edges[self.model.place(self.last), self.model.place(xy)]
            if not valid:
                if self.mode.startswith("veto") or anchored:
                    self.last = None
                    self.anchor = None
                    return None
                return self.last
        self.last = xy
        self.age = 0
        self.source = "base" if base["n"] else "reserve"
        if base["n"]:
            self.anchor = xy
            self.elapsed = 0
        return xy
