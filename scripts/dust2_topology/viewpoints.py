"""Жадное покрытие возможных наблюдений по положению и азимуту."""

import numpy as np
from common import D
from frame import HALF, H, Map
from scipy.spatial.distance import cdist


def kernel(x, y, a, b):
    # Половина полезности на диаметре корпуса и при повороте на полугол обзора.
    distance = cdist(x, y, "sqeuclidean") / (2 * HALF) ** 2
    angle = (1 - np.cos(a[:, None] - b[None, :])) / (1 - np.cos(np.deg2rad(40)))
    return np.exp2(-(distance + angle)).astype("f")


def greedy(k, base, n, weight=None):
    """Ленивый жадный максимум суммы лучших покрытий."""
    import heapq

    if weight is not None:
        k = k * weight
        base = base * weight
    best = base.copy()
    scores = np.maximum(k - best, 0).sum(1)
    heap = [(-float(v), i, -1) for i, v in enumerate(scores)]
    heapq.heapify(heap)
    ids = []
    gains = []
    while len(ids) < n:
        v, i, j = heapq.heappop(heap)
        if j == len(ids):
            ids.append(i)
            gains.append(-v)
            best = np.maximum(best, k[i])
        else:
            heapq.heappush(
                heap, (-float(np.maximum(k[i] - best, 0).sum()), i, len(ids))
            )
    return np.array(ids), np.array(gains)


def design():
    m = Map()
    x = m.xyz[m.anchor, :2]
    yaw = m.angle()[m.anchor]
    # Пространственно равномерные станции сохраняют реальную опорную камеру.
    idx = [0]
    dist = np.full(len(x), np.inf)
    while True:
        dist = np.minimum(dist, np.linalg.norm(x - x[idx[-1]], axis=1))
        if dist.max() < 2 * HALF:
            break
        idx.append(dist.argmax())
    candidates = np.repeat(idx, 8)
    b = np.tile(np.arange(8) * np.pi / 4, len(idx))
    y = x[candidates]
    k = kernel(x, y, yaw, b)
    count = len(x) // 2
    order, gain = greedy(k, np.zeros(len(y), "f"), count)
    full = k.max(0)
    grid = kernel(y, y, b, b)
    shots = len(x) // 4
    directed, extra = greedy(grid, full, shots)
    rng = np.random.default_rng(116)
    random = rng.choice(len(b), shots, replace=False)
    # Слабая трёхмерная обусловленность у ближайших по позе исходных видов.
    bank = np.load(D / "clean/sparse.npz")
    points = m.metric(bank["xyz"])
    view = bank["view"]
    quality = []
    for i in np.flatnonzero(bank["valid"]):
        p = points[view == i]
        quality.append(
            np.sqrt(max(np.linalg.eigvalsh(np.cov(p.T))[0], 0)) if len(p) > 3 else 0
        )
    quality = np.array(quality)
    ranks = quality.argsort().argsort() / (len(quality) - 1)
    difficulty = 1 - ranks[k.argmax(0)]
    priority, _ = greedy(grid, full, shots, difficulty)
    pick = np.r_[directed, random, priority]
    station = candidates[pick]
    np.savez(
        H / "shots.npz",
        ids=m.ids[m.anchor][station],
        station=station,
        turn=np.angle(np.exp(1j * (b[pick] - yaw[station]))),
        angle=b[pick],
        budget=shots,
        order=order,
        gain=gain,
        extra=extra,
        uncertainty=1 - full[pick],
        quality=quality,
        coverage=full,
        grid=y,
        heading=b,
        pose_prior=k,
    )
    print(D.name, len(idx), len(x), shots, flush=True)


if __name__ == "__main__":
    design()
