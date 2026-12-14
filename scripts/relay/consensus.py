"""Локальная согласованная оценка. Поправка допускается только при новом геометрическом свидетельстве."""

import numpy as np
from decide import pick, utility
from links import graph
from relations import pack
from visual import ROOT


def refine(g, rows, scores, choice):
    # Усредняем оценки от разных опор в касательном пространстве выбранной станции.
    selected = rows[choice]
    base = int(selected[0])
    c = selected[3:6]
    neighbors = g[base]
    support = {}
    for j, item in enumerate(rows):
        station = int(item[0])
        if station not in neighbors or scores[j] <= 0:
            continue
        rel = neighbors[station]
        q = rel(item[3:6])
        diff = np.linalg.norm(q - c)
        if diff > 0.5:
            continue
        # Заменяем зависимые повторы одного источника одним голосом.
        info = item[8] * item[14] / max(item[10], 0.5) ** 2
        w = info * scores[j]
        if station not in support or w > support[station][0]:
            support[station] = (w, q)
    if not support:
        return c.copy(), 0
    weight, x = zip(*support.values(), strict=True)
    return np.average(x, axis=0, weights=np.maximum(weight, 1e-6)), len(support)


def nearest(g, base, c, second=False):
    pos = {k: v.t for k, v in g[base].items()}
    if second:
        # Расширяем покрытие только если согласны независимые пути длины два.
        options = {}
        for i, first in g[base].items():
            if np.linalg.norm(first.t - c) > 4:
                continue
            for j, q in g[i].items():
                if j not in pos:
                    options.setdefault(j, []).append(first(q.t))
        for j, values in options.items():
            if len(values) < 2:
                continue
            med = np.median(values, axis=0)
            if np.median(np.linalg.norm(values - med, axis=1)) < 0.25:
                pos[j] = med
    keys = list(pos)
    return keys[np.argmin(np.linalg.norm(np.array(list(pos.values())) - c, axis=1))]


def inference(name, mode="time", prefix="both", g=None, second=True):
    seq = np.load(ROOT / ("seq_" + name + ".npz"))
    h, valid = pack(seq["h"], seq["lengths"])
    g = graph() if g is None else g
    scores = utility(np.load(ROOT / f"scores_{name}_{prefix}.npz")[mode].mean(0))
    idx, value = pick(scores, valid)
    center = np.zeros((len(idx), 3))
    addr = np.full((len(idx), 3), -1)
    votes = np.zeros(len(idx), int)
    for i, choice in enumerate(idx):
        if choice < 0 or value[i] < 0:
            continue
        v = h[i, choice]
        base = int(v[0])
        p, n = refine(g, h[i, valid[i]], scores[i], choice)
        center[i] = p
        votes[i] = n
        addr[i] = [
            nearest(g, base, v[3:6]),
            nearest(g, base, p),
            nearest(g, base, p, second),
        ]
    return idx, value, center, addr, votes
