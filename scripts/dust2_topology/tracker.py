"""Общий причинный фильтр PnP для живого потока и записи эксперимента."""

import numpy as np

PASS_LENGTH = 150
MAX_STEP = 0.40
MAX_AGE = 3
MODES = ("single", "hold", "speed", "graph", "confirmed", "unguarded", "cold")


def position(model, row):
    if not row or row["n"] <= 0:
        return None
    xy = model.m.metric(row["center"])[:2]
    return xy if np.isfinite(xy).all() else None


class Tracker:
    """Состояние одной записи. Номера файлов и длина тестового прохода ему неизвестны."""

    def __init__(self, model, mode):
        if mode not in MODES:
            raise ValueError(f"Неизвестный режим {mode}")
        self.model = model
        self.mode = mode
        self.reset()

    def reset(self):
        self.last = self.backup = self.raw = self.source = None
        self.age = self.inliers = 0

    def step(self, base, extra=None):
        xy = position(self.model, base)
        row = base
        source = "base"
        if self.mode in ("confirmed", "unguarded", "cold"):
            alt = position(self.model, extra)
            # Учитываем предыдущее измерение резерва, даже когда основная карта сработала.
            agree = (
                alt is not None
                and self.backup is not None
                and np.linalg.norm(alt - self.backup) <= MAX_STEP
            )
            if xy is None and (agree or self.mode == "unguarded"):
                xy, row, source = alt, extra, "directed"
            self.backup = alt

        self.age += 1
        if self.mode == "single" or self.age > MAX_AGE:
            self.last = None
        accept = xy is not None
        if accept and self.last is not None:
            if self.mode in ("speed", "confirmed", "unguarded", "cold"):
                accept = np.linalg.norm(xy - self.last) <= MAX_STEP * self.age
            elif self.mode == "graph" and self.age == 1:
                accept = bool(
                    self.model.transition[
                        self.model.place(xy), self.model.place(self.last)
                    ]
                )
        elif accept and self.mode == "cold":
            # После сброса одна оценка сама по себе не восстанавливает трек.
            accept = self.raw is not None and np.linalg.norm(xy - self.raw) <= MAX_STEP
        self.raw = xy
        self.inliers = 0
        if accept:
            self.last = xy
            self.source = source
            self.inliers = int(row["n"])
            self.age = 0
        return self.last


def replay(model, rows, mode, extra=None, *, pass_length=PASS_LENGTH):
    """Только пакетная обёртка знает границы проходов. None означает единый поток."""
    tracker = Tracker(model, mode)
    pairs = (
        ((row, None) for row in rows)
        if extra is None
        else zip(rows, extra, strict=True)
    )
    records = []
    for i, (base, alt) in enumerate(pairs):
        if pass_length is not None and i % pass_length == 0:
            tracker.reset()
        xy = tracker.step(base, alt)
        records.append([np.nan, np.nan] if xy is None else xy)
    return np.asarray(records, dtype=float).reshape(-1, 2)
