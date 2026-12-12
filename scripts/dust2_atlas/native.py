"""Проверка графа, реального RGB-интерфейса и пропусков в обзоре."""

import json

import numpy as np
from common import D
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from score import GT, PLAN, E, reg, rotation


def check():
    cfg = json.loads((D / "clean/topology.json").read_text())
    seeds = np.array(cfg["seed_ids"])
    T = np.load(D / "clean/sparse.npz")
    tr, _, _ = reg(T["T"][T["valid"]], T["ids"][T["valid"]])
    live = [json.loads(s) for s in (D / "clean/live.jsonl").read_text().splitlines()]
    q = PLAN["queries"]
    target = cKDTree(GT[seeds, :2]).query(q[:, :2])[1]
    pred = np.array([row["place"] for row in live])
    assert len(pred) == len(target)
    valid = pred >= 0
    run = np.load(E / "clean_queries.npz")
    np.testing.assert_array_equal(valid, run["valid"])
    dirs = rotation(q)[:, :, 2] @ tr[1].T @ np.array(cfg["basis"])[:, :2]
    sectors = (np.arctan2(dirs[:, 1], dirs[:, 0]) * 4 / np.pi // 1).astype(int) % 8
    seen = np.array(cfg["yaw_counts"])[target, sectors] > 0
    out = {
        "places": len(seeds),
        "physical": len(cfg["physical"]),
        "inferred": len(cfg["inferred"]),
        "visual": len(cfg["visual"]),
        "suggestions": len(cfg["candidates"]),
        "n": len(q),
        "correct": int(sum(target == pred)),
        "reject": int(sum(~valid)),
    }
    for k, m in [("seen", seen), ("missing", ~seen)]:
        out[k] = [int(sum(m & ~valid)), int(sum(m))]
    adj = np.zeros((len(seeds), len(seeds)))
    for field in ("physical", "inferred"):
        for i, j, pairs in cfg[field]:
            assert all(b - a == 8 for a, b in pairs)
            adj[i, j] = adj[j, i] = 1
        dist, prev = shortest_path(adj, directed=False, return_predecessors=True)
        a, b = map(
            int,
            np.unravel_index(
                np.where(np.isfinite(dist), dist, -1).argmax(), dist.shape
            ),
        )
        route = [b]
        while b != a:
            b = int(prev[a, b])
            route.append(b)
        out[field + "_reach"] = int(np.isfinite(dist).sum() - len(seeds))
        out[field + "_example"] = route[::-1]
    (E / "native.json").write_text(json.dumps(out, indent=2) + "\n")
    print(D, out)


if __name__ == "__main__":
    check()
