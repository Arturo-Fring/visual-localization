"""Проекция Pi3X, поле высот и наблюдаемое пространство конфигураций."""

import numpy as np
from frame import CELL, HALF, D, H, Map, depth, rays
from scipy import ndimage as nd
from scipy.spatial import cKDTree


def observations(m):
    # Один и тот же угловой шаг по поверхности для всех видов.
    ray = rays()[::3, ::3].reshape(-1, 3)
    for i, c, r in zip(m.ids, m.xyz, m.rot, strict=True):
        z, conf = depth(i)
        z = z[::3, ::3].ravel() * m.scale
        use = (z > 0.2) & (z < 7) & (conf[::3, ::3].ravel() >= np.median(conf) * 0.5)
        xyz = (ray[use] * z[use, None]) @ r.T + c
        ij = m.cell(xyz[:, :2])
        good = ((ij >= 0) & (ij < m.shape)).all(1)
        yield np.ravel_multi_index(ij[good].T, m.shape), xyz[good, 2]


def build(sensor_depth=False):
    m = Map()
    size = np.prod(m.shape)
    # Гистограмма кандидатов на поверхность земли, разрешение 1 см.
    hist = np.zeros((size, 71), "i4")
    for ix, z in observations(m):
        j = np.rint((z + 0.55) * 100).astype(int) + 35
        sel = (j >= 0) & (j < 71)
        np.add.at(hist, (ix[sel], j[sel]), 1)
    count = hist.sum(1).reshape(m.shape)
    sm = nd.gaussian_filter1d(hist.astype("f"), 2, axis=1)
    floor = (sm.argmax(1).reshape(m.shape) - 35) * 0.01 - 0.55
    # Вблизи камеры также известна номинальная высота подвеса.
    dist, j = cKDTree(m.xyz[:, :2]).query(m.xy)
    path = dist < 0.36
    missing = count < 4
    floor[path & missing] = m.xyz[j[path & missing], 2] - 0.55
    unknown = missing & ~path
    distance, indices = nd.distance_transform_edt(unknown, return_indices=True)
    floor = nd.median_filter(floor[tuple(indices)], size=3)
    hit = np.zeros(size, int)
    support = np.zeros(size, int)
    for ix, z in observations(m):
        h = z - floor.ravel()[ix]
        hit[np.unique(ix[(h > 0.045) & (h < 0.65)])] += 1
        support[np.unique(ix[abs(h) <= 0.045])] += 1
    # Повторные пиксели одного вида дают один голос.
    hit = hit.reshape(m.shape)
    support = support.reshape(m.shape)
    if sensor_depth:
        # Измеренная глубина обследования. Подтверждение пола тремя разными кадрами.
        visible = (support >= 3) & (support > 4 * hit)
    else:
        cfg = np.load(D / "cells_refine_pix_mv3.npz")
        points = cfg["origin"] + cfg["xy"] @ cfg["B"][:, :2].T * cfg["pitch"]
        xy = m.metric(points)[:, :2]
        near, k = cKDTree(xy).query(m.xy)
        free, wall = cfg["votes"][k].transpose(2, 0, 1)
        visible = (near < 0.106) & (free >= 3) & (free > 4 * wall)
    np.savez(
        H / "terrain.npz",
        floor=floor,
        count=count,
        dist=dist,
        hit=hit,
        support=support,
        missing=distance * CELL,
        visible=visible,
    )
    print(D.name, visible.sum(), path.sum(), flush=True)


def robot(floor, half):
    offsets = np.array([[a, b] for a in [-half, 0, half] for b in [-half, 0, half]])
    design = np.c_[offsets, np.ones(9)]
    # Девять точек опоры. Наклон и остаток локальной плоскости.
    h = np.array(
        [nd.shift(floor, -d / CELL, order=1, mode="nearest") for d in offsets]
    ).reshape(9, -1)
    coef = np.linalg.pinv(design) @ h
    slope = np.rad2deg(np.arctan(np.linalg.norm(coef[:2], axis=0)))
    residual = np.max(abs(design @ coef - h), axis=0)
    return slope.reshape(floor.shape), residual.reshape(floor.shape)


def maps(half=HALF):
    a = np.load(H / "terrain.npz")
    floor = a["floor"]
    slope, residual = robot(floor, half)
    blocked = (a["hit"] >= 2) & (a["hit"] >= a["support"])
    reach = nd.distance_transform_edt(~blocked) * CELL
    confident = nd.maximum_filter(a["missing"], size=2 * round(half / CELL) + 1)
    # По диагонали квадратного профиля возможны большие расстояния до стен.
    n = int(np.ceil(half / CELL))
    footprint = nd.maximum_filter(blocked, size=2 * n + 1)
    known = (a["visible"] | (a["dist"] <= 0.36)) & (confident <= 0.32)
    base = known & ~footprint
    contact = base & (slope <= 8) & (residual <= 0.025)
    return {
        "slice": a["visible"],
        "circle": known & (reach > half),
        "square": base,
        "contact": contact,
        "smooth": base & (slope <= 8) & (residual <= 0.05),
        "seen": a["dist"] <= 0.15,
    }


if __name__ == "__main__":
    build()
