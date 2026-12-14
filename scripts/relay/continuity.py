"""Динамическое программирование на графе достижимости с явным решением об отказе."""

import numpy as np
from decide import utility
from links import graph
from relations import pack, reset
from visual import ROOT


class Path:
    def __init__(self, g, horizon, velocity=1.0):
        self.g = g
        self.horizon = horizon
        self.velocity = velocity
        self.previous = []
        self.age = 0.0

    def step(self, h, s, dt):
        # Предыдущий слой создаёт только ограничение. На выходе всегда свежая регистрация.
        self.age += dt
        if self.age > self.horizon:
            self.previous = []
        ids = np.flatnonzero(s >= 0)
        if not len(ids):
            return -1, 0
        if not self.previous:
            j = int(np.argmax(s))
            self.previous = [h[j]]
            self.age = 0
            return j, 0
        limit = 0.5 + self.age * self.velocity
        selected = []
        for j in ids:
            x = h[j]
            for y in self.previous:
                link = self.g[int(y[0])].get(int(x[0]))
                if link is not None and np.linalg.norm(link(x[3:6]) - y[3:6]) <= limit:
                    selected.append(j)
                    break
        if not selected:
            return -1, len(ids)
        j = selected[int(np.argmax(s[selected]))]
        # Сохраняем связный набор объяснений, не более одного на исходную станцию.
        leader = h[j]
        seen = set()
        self.previous = []
        for a in sorted(selected, key=lambda k: -s[k]):
            st = int(h[a, 0])
            link = self.g[int(leader[0])].get(st)
            if st in seen or link is None:
                continue
            if np.linalg.norm(link(h[a, 3:6]) - leader[3:6]) <= 0.5:
                self.previous.append(h[a])
                seen.add(st)
        self.age = 0
        return j, len(ids) - len(selected)


def choose(name, horizon, mode="time", g=None):
    seq = np.load(ROOT / ("seq_" + name + ".npz"))
    h, valid = pack(seq["h"], seq["lengths"])
    s = utility(np.load(ROOT / f"scores_{name}_both.npz")[mode].mean(0))
    g = graph() if g is None else g
    path = Path(g, horizon)
    starts = reset(name, len(h))
    idx = []
    filtered = []
    for i, dt in enumerate(seq["dt"]):
        if starts[i]:
            path = Path(g, horizon)
        j, n = path.step(h[i, valid[i]], s[i, valid[i]], float(dt))
        idx.append(j)
        filtered.append(n)
    return np.array(idx), np.array(filtered)


class Frontier:
    """Максимальное правдоподобие пути с возможностью старта заново на каждом шаге."""

    def __init__(self, g):
        self.g = g
        self.last = []
        self.gap = 0.0

    def step(self, h, s, dt):
        self.gap += dt
        active = np.flatnonzero(s >= 0)
        if not len(active):
            self.last = []
            return -1, 0
        # Альтернатива старта имеет ту же априорную массу, что и продолжение.
        # Нормировка лучшим путём защищает от зависимости от длины эпизода.
        trace = []
        best = -np.inf
        take = -1
        support = 0
        for j in active:
            x = h[j]
            prev = self.g[int(x[0])]
            continuation = 0.0
            for y, p in self.last:
                link = prev.get(int(y[0]))
                if link is None:
                    continue
                gap = np.linalg.norm(x[3:6] - link(y[3:6]))
                yaw = abs(np.angle(np.exp(1j * (x[6] - link.yaw - y[6]))))
                loss = 0.5 * (
                    (gap / np.hypot(0.25, self.gap)) ** 2
                    + (yaw / np.hypot(0.15, self.gap)) ** 2
                )
                continuation = max(continuation, p * np.exp(-loss))
            # Мягкое предпочтение. Пустая смежность не является свидетельством ошибки.
            value = (1 + s[j]) * (1 + continuation)
            trace.append((x, value))
            if value > best:
                best = value
                take = j
                support = continuation
        self.last = [(x, v / best) for x, v in trace]
        return take, support


def follow(h, valid, score, dt, starts, g):
    path = Frontier(g)
    out = []
    for i, interval in enumerate(dt):
        if starts[i]:
            path = Frontier(g)
        out.append(path.step(h[i, valid[i]], score[i, valid[i]], interval))
    return np.array(out)[:, 0].astype(int), np.array(out)[:, 1]
