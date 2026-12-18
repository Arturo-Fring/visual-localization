"""Внешняя проверка готового пути. Не вызывается локализатором или поиском."""

import json
from functools import lru_cache

import numpy as np
from catalog import paths
from control import align
from profiles import CELL
from roads import control
from room_data import OLD


@lru_cache(2)
def reference(key):
    p, _, mode, site = paths(key)
    if mode != "stereo":
        raise ValueError("Разбор Q0 доступен только на двух стереокартах")
    rot, t, _ = align(mode, site)
    origin = np.load(p / "auto.npz")["origin"]
    with np.load(OLD / site / "nav.npz") as f:
        nav = {k: f[k] for k in ("origin", "step", "d")}
    return origin, rot[:2, :2], t[:2], nav


def clearance(key, ij):
    """Тот же ближайший узел NavMesh, что и в roads.control. Вне карты — NaN."""
    origin, rot, t, nav = reference(key)
    world = (origin + CELL * np.asarray(ij)) @ rot + t
    index = np.rint((world - nav["origin"]) / nav["step"]).astype(int)
    ok = ((index >= 0) & (index < nav["d"].shape)).all(axis=1)
    d = np.full(len(ij), np.nan, dtype=nav["d"].dtype)
    d[ok] = nav["d"][tuple(index[ok].T)]
    return d


def samples(cells):
    xy = np.asarray(cells)
    result = np.empty((len(xy) * 2 - 1, 2))
    result[::2] = xy
    result[1::2] = (xy[:-1] + xy[1:]) / 2
    return result


def review(key, planner, route, stats):
    """Разделяем нарушение внутренней модели и расхождение с внешним допуском."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import csr_matrix
    from regions import CELL as GRAPH_UNIT

    cells = np.array(route["cells"])
    g = planner.g
    ij = tuple(cells.T)
    ids = planner.road.index[ij]
    assert g["mask"][ij].all() and (ids >= 0).all()
    assert (np.abs(np.diff(cells, axis=0)).sum(1) == 1).all()
    assert ids[-1] == planner.goals[route["goal"]]
    cost = 1 + (planner.limit / np.maximum(g["margin"][ij].astype(float), CELL)) ** 2
    # Сравнение стоимости рёбер графа с независимым расчётом по клеткам.
    weights = np.asarray(planner.road.graph[ids[:-1], ids[1:]]).ravel()
    np.testing.assert_allclose(
        weights / GRAPH_UNIT, (cost[:-1] + cost[1:]) / 2, rtol=2e-6
    )
    # Независимо строим четыре соседства без вызова RasterGraph.
    left, right = [], []
    for axis in (0, 1):
        ind = np.moveaxis(planner.road.index, axis, 0)
        valid = (ind[1:] >= 0) & (ind[:-1] >= 0)
        left.extend(ind[1:][valid])
        right.extend(ind[:-1][valid])
    c = (
        1
        + (planner.limit / np.maximum(g["margin"][g["mask"]].astype(float), CELL)) ** 2
    )
    graph = csr_matrix(
        ((c[left] + c[right]) * CELL / 2, (left, right)), shape=(len(c), len(c))
    )
    optimal = dijkstra(graph, directed=False, indices=ids[0])[ids[-1]]
    np.testing.assert_allclose(weights.sum() * CELL / GRAPH_UNIT, optimal, rtol=2e-6)
    xy = samples(cells)
    d = clearance(key, xy)
    ok = d >= 0.45
    origin, rot, t, _ = reference(key)
    np.testing.assert_array_equal(
        ok, control(planner.site)((origin + CELL * xy) @ rot + t)
    )
    assert (~ok).sum() == stats["bad_samples"]
    assert len(xy) == stats["samples"]
    bad = np.flatnonzero(~ok)
    # Отдельно проверяем локальный запас вокруг центров и измеренность пола.
    p, out, _, _ = paths(key)
    a = np.load(out / "profiles/base/automatic.npz")
    grid = np.load(p / "auto.npz")
    assert not g["edits"].any() and not a["reason"][ij].any()
    assert np.isclose(planner.limit, 0.426) and int(a["k"]) == 9
    return {
        "goal": route["goal"],
        "places": route["places"],
        "steps": len(cells) - 1,
        "meters": route["meters"],
        "graph_unit": GRAPH_UNIT,
        "weighted_cost_m": round(float(optimal), 5),
        "body_m": planner.limit * 2,
        "half_grid_m": int(a["k"]) * CELL,
        "base_violations": int((~g["mask"][ij]).sum()),
        "floor_interpolated_centers": int((~np.isfinite(grid["raw"][ij])).sum()),
        "lowest_center_margin_m": round(float(g["margin"][ij].min()), 4),
        "control_min_m": round(float(np.nanmin(d)), 4),
        "control_bad_centers": int((~ok[::2]).sum()),
        "control_bad_midpoints": int((~ok[1::2]).sum()),
        "ends": cells[[0, -1]].tolist(),
        "first_conflict_ij": xy[bad[0]].tolist() if len(bad) else None,
        "first_conflict_m": round(float(bad[0]) * CELL / 2, 4) if len(bad) else None,
        "cells": cells.tolist(),
        "control_bad": bad.tolist(),
    }


if __name__ == "__main__":
    from pathlib import Path
    from defense import Planner, records

    folder = Path("docs/lab_evidence/relay")
    stats = json.loads((folder / "defense.json").read_text())
    output = {}
    for key in ("office", "replica"):
        p = Planner(key)
        plan = p.route(next(records(key))["h"], stats[key]["control_goal"])
        data = review(key, p, plan, stats[key])
        # Не дублируем полилинию Office в Git.
        data.pop("cells")
        output[key] = data
    print(json.dumps(output, indent=2, allow_nan=False))
