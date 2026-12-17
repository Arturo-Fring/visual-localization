"""Проверка мест, граничных переходов и непрерывности маршрута для каждой версии."""

import json
from pathlib import Path

import numpy as np
from catalog import BUILDS, paths
from profiles import (
    CELL,
    clearance_map,
    configured,
    inputs,
    profile_for,
    read,
    revisions,
)
from profiles import auto as compute_auto
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import label


def inspect(key, name):
    folder, c, g = read(key, name)
    a = np.load(paths(key)[0] / "auto.npz")
    auto = np.load(folder / "automatic.npz")
    r = auto["reason"]
    if "obstacle_edits" in g:
        delta = g["obstacle_edits"]
        obs = np.where(delta == 0, auto["obstacle"], delta == -1)
        np.testing.assert_array_equal(obs, g["obstacle"])
        r = clearance_map(auto["support_reason"], obs, int(auto["k"]))
        np.testing.assert_array_equal(r, g["reason"])
    if name == "base":
        # На Survey уже другой габарит и полный диапазон Z.
        np.testing.assert_array_equal(
            r, compute_auto(*inputs(key), configured(profile_for(key)))["reason"]
        )
        if profile_for(key) == "room":
            np.testing.assert_array_equal(r, a["reason"])
    mask = g["mask"]
    np.testing.assert_array_equal(
        mask, ((r == 0) | (g["edits"] == 1)) & (g["edits"] != -1)
    )
    n = len(g["centers"])
    for k in ("labels", "parents"):
        ids = g[k]
        np.testing.assert_array_equal(ids >= 0, mask)
        assert label(ids, connectivity=1, background=-1).max() == ids.max() + 1
    np.testing.assert_array_equal(g["labels"][tuple(g["centers"].T)], np.arange(n))
    if n:
        np.testing.assert_array_equal(
            g["parents"][mask], g["parents"][tuple(g["centers"].T)][g["labels"][mask]]
        )
    u, v = g["edges"].T
    edges = csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    assert (
        connected_components(edges, directed=False)[0]
        == nd.label(mask)[1]
        == c["stats"]["parts"]
    )
    for pair, (m, i, j, x, y) in zip(g["edges"], g["portals"], strict=True):
        i, j, x, y = map(int, (i, j, x, y))
        assert abs(i - x) + abs(j - y) == 1
        assert set(pair) == {g["labels"][i, j], g["labels"][x, y]}
        assert np.isclose(m, min(g["margin"][i, j], g["margin"][x, y]))
    route = g["path"]
    if len(route):
        np.testing.assert_array_equal(route[[0, -1]], c["ends"])
        assert mask[tuple(route.T)].all()
        assert (np.abs(np.diff(route, axis=0)).sum(1) == 1).all()
        assert np.isclose(c["stats"]["length"], (len(route) - 1) * CELL)
        assert all(
            edges[i, j] or edges[j, i]
            for i, j in zip(g["names"][:-1], g["names"][1:], strict=True)
        )
    else:
        assert c["stats"]["length"] is None
    return c["stats"]


def cases(folder):
    a = np.load(folder / "audit.npz")
    missing = ~a["ok"]
    runs = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2)
    gap = None
    if len(runs):
        i, j = runs[np.diff(runs, axis=1).argmax()]
        gap = [int(i), int(j - 1)]
    worst = int(np.nanargmax(a["error"]))
    return {
        "longest_refusal": gap,
        "largest_xy_frame": worst,
        "largest_xy_m": round(float(a["error"][worst]), 3),
    }


def run():
    report = {}
    for key in BUILDS:
        root = paths(key)[1] / "profiles"
        folder = root / "base"
        row = {name: inspect(key, name) for name in revisions(key)}
        if profile_for(key) != "room":
            # У Survey свой протокол запросов и свои записи. Исторический отчёт ROOM — шесть сборок.
            continue
        row["audit"] = json.loads((folder / "audit.json").read_text())
        row["rrd"] = json.loads((folder / "verified.json").read_text())
        row["examples"] = cases(folder)
        assert row["audit"]["refused"] + row["audit"]["other"] == row["rrd"]["clears"]
        report[key] = row
        print(key, row["examples"])
    dest = Path("docs/lab_evidence/studio")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
