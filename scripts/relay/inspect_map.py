"""Проверка восстановленных рёбер по эталону только после построения карты."""

import json

import numpy as np
from visual import ROOT, rotation


def stats():
    e = np.load(ROOT / "links.npz")["edges"]
    d = np.load(ROOT / "eval/world.npz")
    c = d["poses"][::6]
    u, v = e[:, :2].T.astype(int)
    err = np.linalg.norm(
        c[u, :3]
        + np.array([rotation(a) @ x for a, x in zip(c[u, 3], e[:, 3:6], strict=True)])
        - c[v, :3],
        axis=1,
    )
    angle = np.rad2deg(abs(np.angle(np.exp(1j * (c[u, 3] + e[:, 2] - c[v, 3])))))
    table = []
    for n in [0, 1, 2, 3]:
        m = e[:, 7] >= n
        table.append(
            {
                "cycles": n,
                "size": int(m.sum()),
                "nodes": len(set(e[m, :2].ravel())),
                "q": np.percentile(err[m], [50, 90, 99]).round(4).tolist(),
                "angle": np.percentile(angle[m], [50, 90, 99]).round(3).tolist(),
                "bad": int((err[m] > 0.5).sum()),
            }
        )
    print(table)
    (ROOT / "eval/links.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    stats()
