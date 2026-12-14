"""Проверка разрыва на фиксированных концах и чувствительности к высоте."""

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from profiles import CELL, build, inputs, paths, read


def study():
    key = "replica"
    _, spec, base = read(key, "base")
    ends = base["centers"][[11, 12]]
    cells = [[261, 134], [261, 135]]
    for subset in ([], cells[:1], cells[1:], cells):
        patch = [{"action": "remove", "cells": [q]} for q in subset]
        name = build(key, spec["parameters"], patch, ends)
        _, config, graph = read(key, name)
        print(subset, name, config["stats"]["parts"], config["stats"]["length"],
              graph["names"].tolist())

    # Проверяем продолжение поверхности за пределами полосы высот.
    grid, _ = inputs(key)
    mesh = np.load(paths(key)[0] / "surface.npz")
    v, tri = mesh["v"], mesh["tri"]
    ij = np.rint((v[:, :2] - grid["origin"]) / CELL).astype(int)
    shape = grid["floor"].shape
    ok = ((ij >= 0) & (ij < shape)).all(1)
    h = np.full(len(v), np.nan)
    h[ok] = v[ok, 2] - grid["floor"][tuple(ij[ok].T)]
    edges = coo_matrix((np.ones(tri.size, "u1"),
                        (tri.ravel(), np.roll(tri, 1, axis=1).ravel())),
                       shape=(len(v), len(v)))
    n, labels = connected_components(edges, directed=False)
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    np.fmin.at(low, labels, h)
    np.fmax.at(high, labels, h)
    c = spec["parameters"]
    valid = (h > c["clearance"]) & (h < c["height"])
    # Кандидат для проверки: все вершины близки к верхнему порогу,
    # их компоненты целиком висят над полом и продолжаются выше порога.
    near = c["height"] - float(mesh["voxel"])
    weak = (h >= near) & (low[labels] >= near) & (high[labels] >= c["height"])
    obs = np.zeros(shape, bool)
    obs[tuple(ij[valid].T)] = True
    candidates = obs.copy()
    candidates[tuple(ij[valid & ~weak].T)] = False
    print("Клетки, кандидаты, группы 8-связности:", obs.sum(), candidates.sum(),
          nd.label(candidates, np.ones((3, 3)))[1])
    for q in cells:
        for i in np.flatnonzero(valid & (ij == q).all(1)):
            k = labels[i]
            print(q, v[i], h[i], low[k], high[k], candidates[tuple(q)])


if __name__ == "__main__":
    study()
