"""Контроль одинаковых пар концов и внутренних точек пути. Код проверки не участвует в планировании."""

import json
import sys

import numpy as np
from control import align, survey_truth
from floorplan import STEP, load
from places import road
from room_data import OLD, ROOT, bundle
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra


def control(site):
    if site == "court":
        p = OLD.parent / "dust2/topology/court"
        data = dict(np.load(p / "eval/physical.npz"))
        grid = data["code"] == 4
        origin = np.load(p / "frame.npz")["origin"]

        def project(x):
            return (
                (x - data["translation"]) @ data["rot"].T / data["scale"] - origin
            ) / 0.1
    else:
        f = dict(np.load(OLD / site / "nav.npz"))
        grid = f["d"] >= 0.45

        def project(x):
            return (x - f["origin"]) / f["step"]

    def check(world):
        ij = np.rint(project(world)).astype(int)
        ok = (ij >= 0).all(-1) & (ij < grid.shape).all(-1)
        valid = ok.copy()
        valid[ok] = grid[tuple(ij[ok].T)]
        return valid

    return check


def run(mode, site):
    a = load(mode, site)
    p = bundle(mode, site)
    r, t, _ = align(mode, site)
    R = r[:2, :2]
    T = t[:2]
    survey = survey_truth(site)
    # Концы задаёт оценщик. Планировщик получает только два адреса в координатах карты.
    ids = np.linspace(0, len(survey) // 2 - 1, 32).round().astype(int)
    targets = survey[ids, :2]
    cell = ((targets - T) @ R.T - a["origin"]) / STEP
    check = control(site)
    pairs = np.column_stack(np.triu_indices(32, 1))
    ok = check(targets)
    wanted = ok[pairs].all(1) & (
        np.linalg.norm(targets[pairs[:, 0]] - targets[pairs[:, 1]], axis=1) > 1.0
    )
    world = lambda ij: (ij * STEP + a["origin"]) @ R + T
    path = np.load(p / "places.npz")["path"]
    result = {
        "requested": int(wanted.sum()),
        "example_bad": int((~check(world(path))).sum()),
        "example": len(path),
    }
    dest = ROOT / "eval/roads" / mode / site
    dest.mkdir(exist_ok=True, parents=True)
    results = {}
    for name, mask in [
        ("narrow", a["narrow"] == 0),
        ("body", a["allowed"]),
        ("extra", nd.minimum_filter(a["allowed"], 5)),
    ]:
        g = road(mask)
        distance, ix = g.tree.query(cell)
        usable = distance * STEP <= STEP / np.sqrt(2) + 1e-8
        good = check(world(g.ij))
        mid = check(world((g.ij[g.a] + g.ij[g.b]) * 0.5))
        bad = np.zeros((*mask.shape, 2), bool)
        low = np.minimum(g.ij[g.a], g.ij[g.b])
        axis = (g.ij[g.a, 0] == g.ij[g.b, 0]).astype(int)
        bad[low[:, 0], low[:, 1], axis] = ~mid
        state = np.zeros(len(pairs), "i1")
        for i in np.flatnonzero(usable):
            d, prev = dijkstra(g.graph, indices=ix[i], return_predecessors=True)
            for k in np.flatnonzero((pairs[:, 0] == i) & usable[pairs[:, 1]]):
                j = ix[pairs[k, 1]]
                if not np.isfinite(d[j]):
                    continue
                chain = [j]
                while chain[-1] != ix[i]:
                    chain.append(prev[chain[-1]])
                xy = g.ij[chain]
                lo = np.minimum(xy[1:], xy[:-1])
                axis = (np.diff(xy[:, 0]) == 0).astype(int)
                safe = good[chain].all() and not bad[lo[:, 0], lo[:, 1], axis].any()
                state[k] = 1 + int(safe)
        results[name] = state
        result[name] = {
            "cells": len(g.ij),
            "false_cells": int((~good).sum()),
            "ends": int(usable.sum()),
            "paths": int((state[wanted] > 0).sum()),
            "verified": int((state[wanted] == 2).sum()),
        }
    np.savez(dest / "pairs.npz", pairs=pairs, wanted=wanted, **results)
    (dest / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        mode,
        site,
        result["requested"],
        [
            (k, v["paths"], v["verified"])
            for k, v in result.items()
            if isinstance(v, dict)
        ],
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(*name.split("/"))
