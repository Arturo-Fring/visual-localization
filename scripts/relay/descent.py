"""Спуск по графу станций при неполном наборе соседей. Поза остаётся неизменной."""

import json
from pathlib import Path

import numpy as np
from acquisition import mask_graph
from atlas_links import atlas
from consensus import nearest
from visual import ROOT


def descend(adj, station, point):
    visited = set()
    while station not in visited:
        visited.add(station)
        k = nearest(adj, station, point)
        if k in visited:
            return station
        nxt = adj[k][station](point)
        if np.linalg.norm(nxt) >= np.linalg.norm(point):
            return station
        point, station = nxt, k
    return station


def audit():
    from scipy.spatial import cKDTree

    g = atlas("closure")
    c = np.load(ROOT / "eval/world.npz")["poses"][::6, :3]
    table = {}
    for name in ("dev", "noisy", "test", "stress", "repeat", "blind", "cut", "east"):
        ref = {"noisy": "dev", "stress": "test", "cut": "blind", "east": "blind"}.get(
            name, name
        )
        mask = {"cut": "available.npy", "east": "available_east.npy"}.get(name)
        keep = np.load(ROOT / mask) if mask else np.ones(len(c), bool)
        adj = mask_graph(g, keep)
        d = dict(np.load(ROOT / f"transport_{name}_fresh.npz"))
        ix = d["address"] >= 0
        out = np.array([descend(adj, int(x[0]), x[3:6]) for x in d["h"][ix]])
        q = np.load(ROOT / f"eval/{ref}.npz")["poses"][ix, :3]
        correct = cKDTree(c).query(q)[1]
        m = keep[correct]
        before = d["address"][ix] == correct
        after = out == correct
        table[name] = {
            "eligible": int(m.sum()),
            "before": int(before.sum()),
            "after": int(after.sum()),
            "fixed": int((~before & after).sum()),
            "lost": int((before & ~after).sum()),
        }
        print(name, table[name], flush=True)
    file = Path("docs/lab_evidence/relay/descent.json")
    if file.exists():
        assert table == json.loads(file.read_text())
    else:
        file.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    audit()
