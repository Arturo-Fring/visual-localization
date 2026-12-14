"""Подтверждение рёбер разными направлениями внутри одной панорамы."""

from collections import defaultdict

import numpy as np
from visual import ROOT, Pose


def build():
    data = np.load(ROOT / "links.npz")
    possible = defaultdict(list)
    for u, v, angle, x, y, z, n, spread, rms, w in data["pairs"]:
        if n < 6 or spread < 0.25:
            continue
        i, j = int(u) // 6, int(v) // 6
        p = Pose(angle, [x, y, z])
        if i > j:
            i, j = j, i
            u, v = v, u
            p = p.inv()
        possible[i, j].append((int(u) % 6, int(v) % 6, p, w))
    rows = []
    for u, v, yaw, x, y, z, w, c, n in data["edges"]:
        base = Pose(yaw, [x, y, z])
        chosen = []
        for a, b, p, weight in sorted(possible[int(u), int(v)], key=lambda x: -x[-1]):
            if np.linalg.norm(p.t - base.t) + 6 * abs(np.sin((p.yaw - yaw) / 2)) > 0.4:
                continue
            if any(l == a or r == b for l, r in chosen):
                continue
            chosen.append((a, b))
        distance = 0
        for a, b in chosen:
            for l, r in chosen:
                da, db = abs(a - l), abs(b - r)
                distance = max(distance, min(da, db, 6 - da, 6 - db))
        rows.append((len(chosen), distance))
    np.save(ROOT / "witness.npy", rows)


def atlas(mode):
    if mode == "closure":
        return closure()
    e = np.load(ROOT / "links.npz")["edges"]
    a, b, _ = np.load(ROOT / "checks.npy").reshape(-1, 2, 3).sum(1).T
    channels, span = np.load(ROOT / "witness.npy").T
    majority = 2 * e[:, 7] > e[:, 8]
    witness = (span >= 2) & (a > b)
    strong = majority & (a > 2 * b)
    _, _, conflict, photo, mismatch = np.load(ROOT / "overlap.npy").T
    clean = photo > 3 * (mismatch + conflict)
    accepted = (photo > 2 * (mismatch + conflict)) & (e[:, 7] > 0)
    options = {
        "photo": clean,
        "photo_cycle": accepted,
        "photo_strict": clean & majority,
        "base": strong,
        "dual": witness,
        "either": strong | witness,
        "wide": (channels >= 2) & (a > b) & (e[:, 7] > 0),
        "all": e[:, 7] >= 0,
    }
    g = [{i: Pose()} for i in range(950)]
    for u, v, angle, x, y, z, w, c, n in e[options[mode]]:
        p = Pose(angle, [x, y, z])
        g[int(u)][int(v)] = p
        g[int(v)][int(u)] = p.inv()
    return g


if __name__ == "__main__":
    build()


def closure():
    g = atlas("photo")
    added = [dict(row) for row in g]
    for i, adj in enumerate(g):
        paths = defaultdict(list)
        for k, r in adj.items():
            for j, q in g[k].items():
                if j <= i or j in adj:
                    continue
                p = r.compose(q)
                if np.linalg.norm(p.t) < 6:
                    paths[j].append(p)
        for j, poses in paths.items():
            if len(poses) < 2:
                continue
            t = np.array([p.t for p in poses])
            a = np.array([p.yaw for p in poses])
            center = np.median(t, axis=0)
            angle = np.angle(np.exp(1j * a).sum())
            error = np.linalg.norm(t - center, axis=1) + 6 * abs(
                np.sin((a - angle) / 2)
            )
            if (error < 0.4).sum() <= len(poses) / 2:
                continue
            p = Pose(angle, center)
            added[i][j] = p
            added[j][i] = p.inv()
    return added
