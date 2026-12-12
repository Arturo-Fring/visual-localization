"""Жадный выбор пар ракурсов по убывающей отдаче от покрытия."""

import heapq
import shutil

import numpy as np
from field_data import BASE, METHODS, REPEAT, SECOND, THIRD, D, H, Map, P
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def select(utility, base, n):
    # Верхние оценки предельного выигрыша устаревают только в сторону завышения.
    if len(utility) % 8 or not 0 <= n <= len(utility) // 8:
        raise ValueError("Нужно восемь направлений на станцию и достижимый бюджет")
    chosen = []
    used = set()
    best = base.copy()
    scores = np.maximum(utility - base, 0).sum(axis=1)
    heap = [(-float(v), i, -1) for i, v in enumerate(scores)]
    heapq.heapify(heap)
    gain = []
    while len(chosen) < n:
        v, i, step = heapq.heappop(heap)
        if i // 8 in used:
            continue
        if step != len(chosen):
            delta = float(np.maximum(utility[i] - best, 0).sum())
            heapq.heappush(heap, (-delta, i, len(chosen)))
        else:
            chosen.append(i)
            used.add(i // 8)
            gain.append(-v)
            best = np.maximum(utility[i], best)
    return np.array(chosen), gain


def design(version, model):
    tab = np.load(P / "features.npz")
    pose = tab["centers"][:, :2]
    n = int(tab["grid"])
    budget = int(np.ceil(n / 20))
    m = Map()
    region = np.load(H / "regions.npz")
    d = cKDTree(m.xyz[:, :2]).query(pose[:n])[0]
    available = np.flatnonzero(
        (d >= 0.45) & (region["radius"][tuple(tab["ij"].T)] >= 0.3)
    )
    probability = np.load(P / f"forecast{version}.npz")[model]
    az = tab["angles"][::4]
    # Сетка планирования и множество целей разделены. За границей допускаем
    # зрительный спрос, но сама по себе видимость не доказывает проходимость.
    targets = np.arange(n)
    if THIRD:
        old = REPEAT / D.name
        first = np.load(old / "features.npz")
        n0 = int(first["grid"])
        inner = region["labels"][tuple(tab["ij"].T)] >= 0
        index = np.r_[np.flatnonzero(inner), np.arange(n, len(pose))]
        np.testing.assert_array_equal(tab["centers"][index], first["centers"])
        budget = int(np.ceil(n0 / 20))
        available = np.intersect1d(available, index[:n0])
        terrain = np.load(H / "terrain.npz")
        targets = np.flatnonzero(
            inner | ((terrain["count"] >= 4) & terrain["visible"])[tuple(tab["ij"].T)]
        )
        alpha = np.zeros(len(pose))
        alpha[index] = np.load(old / "feasibility.npy")
        for f in ("attributes.npz", "groups.npz", "semantic.npz"):
            shutil.copyfile(old / f, P / f)
    prior = tab["x"][targets, ::4, 0].ravel()
    deficit = (1 - probability[targets, ::4]).ravel()
    rng = np.random.default_rng(12871)
    store = {}
    for mode in METHODS:
        if THIRD and mode not in ("rim", "rim_move"):
            previous = np.load(old / "actions.npz")
            jobs = previous[mode]
            jobs[:, 0] = index[jobs[:, 0]]
            store[mode] = jobs
            store[mode + "_gain"] = previous[mode + "_gain"]
            continue
        rows = (
            np.arange(n, len(pose))
            if mode in ("rotate", "turn_cover", "turn_random", "rim")
            else available
        )
        at = np.repeat(rows, 8)
        aim = np.tile(np.arange(8), len(rows))
        candidates = np.broadcast_to(probability[at], (len(at), 32)).copy()
        candidates[np.cos(az[aim, None] - tab["angles"]) > 0.5] = -1
        auxiliary = candidates.argmax(1)
        if mode in ("random", "turn_random"):
            take = rng.choice(len(rows), budget, replace=False) * 8 + rng.integers(
                8, size=budget
            )
            gain = np.full(budget, np.nan)
        else:
            # 2 снимка на станцию. Второй полезен одновременно для регистрации и покрытия.
            dist = np.exp2(
                -cdist(pose[rows], pose[targets], "sqeuclidean") / 0.852**2
            ).astype("f")
            dw = np.exp2(
                -(1 - np.cos(tab["angles"][:, None] - az))
                / (1 - np.cos(np.deg2rad(40)))
            ).astype("f")
            angular = np.maximum(dw[aim * 4], dw[auxiliary])
            kernel = (dist[:, None, :, None] * angular.reshape(-1, 8, 1, 8)).reshape(
                len(at), -1
            )
            weight = (
                np.ones_like(deficit) if mode in ("cover", "turn_cover") else deficit
            )
            kernel *= weight
            if mode in ("guard", "rim_move"):
                # Вероятность получить зарегистрированную станцию по наблюдаемым признакам Mid.
                success = alpha[at] if THIRD else np.load(P / "feasibility.npy")[at]
                kernel = prior * weight + success[:, None] * np.maximum(
                    kernel - prior * weight, 0
                )
            take, gain = select(kernel, prior * weight, budget)
            del kernel
        store[mode] = np.c_[at[take], aim[take] * 4, auxiliary[take]].astype(int)
        store[mode + "_gain"] = gain
    if SECOND:
        original = np.load(BASE / D.name / "actions.npz")
        for k in ("rotate", "risk"):
            np.testing.assert_array_equal(original[k], store[k])
    np.savez(P / "actions.npz", **store)
    print(P, len(available), budget)


if __name__ == "__main__":
    import sys

    design(int(sys.argv[1]), sys.argv[2])
