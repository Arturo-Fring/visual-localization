"""Контрольный генератор. Истинная сетка служит для организации новых запросов."""

import numpy as np
from field_data import (
    BASE,
    EXTENDED,
    FINAL,
    N_DIR,
    REPEAT,
    RINGS,
    ROUND,
    RUNS,
    SITES,
    D,
    H,
    Map,
    P,
)
from regions import RasterGraph
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def plan():
    rng = np.random.default_rng(815411 + (ROUND - 1) * 224648 + SITES.index(D.name))
    m = Map()
    b = np.load(H / "eval/physical.npz")
    world = m.xy @ b["rot"] * b["scale"] + b["translation"]
    direction = np.arctan2(b["rot"][0, 1], b["rot"][0, 0])
    ref = np.load(D / "eval/plan.npz")["poses"]
    dist = cKDTree(ref[:, :2]).query(world)[0]
    free = (b["code"] == 4) & (dist >= 0.35) & (dist <= 2.25)
    if FINAL:
        components, _ = nd.label(b["code"] == 4)
        free &= components == (np.argmax(np.bincount(components.ravel())[1:]) + 1)
    for root in (BASE, REPEAT, EXTENDED)[: ROUND - 1]:
        first = np.load(root / D.name / "eval/probes.npz")["poses"]
        free &= cKDTree(first[:, :2]).query(world)[0] >= 0.2
    comp, _ = nd.label(free)
    keys = np.argsort(np.bincount(comp[free]))[::-1][:RUNS]
    assert len(keys) == RUNS
    rings = []
    # Позиции выбираются в физически допустимой полосе без знания прогноза успеха.
    pool = np.argwhere(free)
    ids = [rng.integers(len(pool))]
    space = np.full(len(pool), np.inf)
    for _ in range(RINGS - 1):
        space = np.minimum(space, np.linalg.norm(pool - pool[ids[-1]], axis=1))
        ids.append(space.argmax())
    for i, j in pool[ids[:RINGS]]:
        angles = rng.uniform(-np.pi, np.pi) + np.arange(N_DIR) * 2 * np.pi / N_DIR
        rings.append(
            np.c_[
                np.tile(world[i, j], (N_DIR, 1)),
                np.full(N_DIR, b["floor"][i, j] + 0.55),
                angles,
                np.full(N_DIR, np.deg2rad(3)),
            ]
        )
    runs = []
    for j, key in enumerate(keys):
        grid = RasterGraph(comp == key)
        assert len(grid.ij) >= 5
        current = rng.integers(len(grid.ij))
        path = [grid.ij[current]]
        while len(path) < 150:
            ds = dijkstra(grid.graph, indices=current)
            end = rng.choice(np.flatnonzero(ds >= np.quantile(ds, 0.8)))
            path.extend(grid.path(current, end)[1:])
            current = end
        ij = np.array(path[:150])
        k = np.arange(150)
        z = b["floor"][tuple(ij.T)] + 0.53 + 0.035 * np.sin(0.07 * k + j)
        yaw = (
            rng.uniform(-np.pi, np.pi)
            + (-1) ** j * 0.041 * k
            + 0.51 * np.sin(k * 0.093 + j)
        )
        runs.append(
            np.c_[
                world[tuple(ij.T)], z, yaw, np.deg2rad(4 + 10 * np.cos(0.069 * k + j))
            ]
        )
    runs = np.array(runs)
    if FINAL:
        # Из первых шести дорожек выбираем попарное продолжение с наибольшим минимальным скачком.
        from itertools import permutations

        options = [
            v
            for v in permutations(range(6))
            if all(v[j] != j and v[v[j]] == j for j in range(6))
        ]

        def separation(v):
            return np.linalg.norm(
                runs[list(v), 75, :2] - runs[:6, 74, :2], axis=1
            ).min()

        best = max(options, key=separation)
        print("Перестановки", best, separation(best))
        runs[:6, 75:] = runs[list(best), 75:]
    else:
        runs[[2, 7], 75:] = runs[[7, 2], 75:]
    poses = np.vstack([*rings, *runs])
    assert np.isfinite(poses).all() and len(np.unique(poses, axis=0)) == len(poses)
    xy = (poses[:, :2] - b["translation"]) @ b["rot"].T / b["scale"]
    out = P / "eval"
    out.mkdir(parents=True, exist_ok=True)
    file = out / "probes.npz"
    if file.exists():
        np.testing.assert_array_equal(np.load(file)["poses"], poses)
    np.savez(
        file,
        poses=poses,
        xy=xy,
        yaw=poses[:, 3] - direction,
        scale=b["scale"],
        stress=np.r_[
            np.arange(RINGS * N_DIR) // N_DIR % 2, np.arange(RUNS * 150) // 150 % 2
        ].astype(bool),
    )
    print(
        P,
        poses.shape,
        np.linalg.norm(
            xy[RINGS * N_DIR + 2 * 150 + 75] - xy[RINGS * N_DIR + 2 * 150 + 74]
        ),
    )


if __name__ == "__main__":
    plan()
