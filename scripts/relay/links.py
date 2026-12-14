"""Спектральное согласование пар 3D–3D с известной вертикалью и проверкой циклов."""

import numpy as np
from visual import ROOT, Pose, reference


def fit(a, b, w):
    # Минимум суммы взвешенных квадратов при свободных сдвиге и повороте вокруг Z.
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-10)
    am = (a * w[:, :, None]).sum(1)
    bm = (b * w[:, :, None]).sum(1)
    x = a - am[:, None]
    y = b - bm[:, None]
    yaw = np.arctan2(
        ((x[:, :, 1] * y[:, :, 0] - x[:, :, 0] * y[:, :, 1]) * w).sum(1),
        ((x[:, :, :2] * y[:, :, :2]).sum(2) * w).sum(1),
    )
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.zeros((len(a), 3, 3), "f")
    r[:, 0, 0] = r[:, 1, 1] = c
    r[:, 1, 0] = s
    r[:, 0, 1] = -s
    r[:, 2, 2] = 1
    t = am - np.einsum("bij,bj->bi", r, bm)
    return yaw, t, np.linalg.norm(x - y @ r.transpose(0, 2, 1), axis=2)


def pair(a, b, ratio):
    # Допуск порядка трёх пикселей на глубине точки. У skybox нет надёжного Z.
    sig = 0.015 + 0.011 * (np.linalg.norm(a, axis=2) + np.linalg.norm(b, axis=2))

    def diff(x):
        return x[:, :, None] - x[:, None, :]

    valid = ratio < 1
    dx = diff(a[:, :, :2])
    dy = diff(b[:, :, :2])
    da = np.sqrt((dx * dx).sum(-1))
    db = np.sqrt((dy * dy).sum(-1))
    bound = np.hypot(sig[:, :, None], sig[:, None, :])
    gap = np.hypot(da - db, diff(a[:, :, 2] - b[:, :, 2]))
    adj = (
        np.maximum(1 - (gap / bound) ** 2, 0)
        * (da > 0.08)
        * valid[:, :, None]
        * valid[:, None, :]
    )
    # Рёбра с общими соседями получают больший вес.
    graph = (adj @ adj) * adj
    w = (1 - ratio).clip(0.01, 1).astype("f")
    for _ in range(5):
        w = np.einsum("bij,bj->bi", graph, w)
        w /= np.maximum(w.max(1, keepdims=True), 1e-10)
    for _ in range(3):
        yaw, t, err = fit(a, b, w / sig**2)
        w = valid * np.maximum(1 - (err / sig) ** 2, 0)
    good = w > 0
    n = good.sum(1)
    spread = np.sqrt(
        (
            (
                (
                    b[:, :, :2]
                    - ((b[:, :, :2] * good[:, :, None]).sum(1) / n.clip(1)[:, None])[
                        :, None
                    ]
                )
                ** 2
            ).sum(2)
            * good
        ).sum(1)
        / n.clip(1)
    )
    rms = np.sqrt((err**2 * good).sum(1) / n.clip(1))
    return np.c_[yaw, t, n, spread, rms, w.sum(1)]


def build():
    _, xyz, off, _ = reference()
    m = dict(np.load(ROOT / "matches/world.npz"))
    i, j = np.indices(m["view"].shape)
    take = (m["ratio"][:, :, 5] < 1) & (off[i + 1] > off[i])
    i, j = i[take], j[take]
    a, b = i, m["view"][i, j]
    keep = np.unique(np.minimum(a, b) * len(off) + np.maximum(a, b), return_index=True)[
        1
    ]
    chunks = []
    for block in range(0, len(keep), 512):
        k = keep[block : block + 512]
        x, y = a[k], b[k]

        def field(name, x=x, k=k):
            return m[name][x, j[k], :40]

        ratio = field("ratio")
        left = xyz[off[x, None] + np.where(ratio < 1, field("query"), 0)]
        right = xyz[off[y, None] + np.where(ratio < 1, field("ref"), 0)]
        chunks.append(np.c_[x, y, pair(left, right, ratio)])
    raw = np.vstack(chunks)
    # Считаем один сильнейший независимый канал на пару станций.
    graph = [{} for _ in range(len(off[:-1]) // 6)]
    for row in raw[np.argsort(-raw[:, -1])]:
        u, v, angle, x, y, z, n, spread, _rms, weight = row
        u, v = int(u) // 6, int(v) // 6
        if n < 6 or spread < 0.25 or v in graph[u]:
            continue
        pose = Pose(angle, [x, y, z])
        graph[u][v] = (pose, weight)
        graph[v][u] = (pose.inv(), weight)
    edges = []
    for i, adj in enumerate(graph):
        for j, (p, w) in adj.items():
            if j < i:
                continue
            compatible = 0
            shared = adj.keys() & graph[j].keys()
            for k in shared:
                via = adj[k][0].compose(graph[k][j][0])
                # Сравнение переноса центра и направления луча длиной три метра.
                error = np.linalg.norm(via.t - p.t) + 6 * abs(
                    np.sin((via.yaw - p.yaw) / 2)
                )
                compatible += int(error < 0.4)
            edges.append([i, j, p.yaw, *p.t, w, compatible, len(shared)])
    edges = np.array(edges)
    np.savez(ROOT / "links.npz", pairs=raw, edges=edges)
    print(raw.shape, edges.shape, "cycles", sum(edges[:, 7] > 0), flush=True)


def graph(minimum=1, strict=True):
    g = [{i: Pose()} for i in range(950)]
    edges = np.load(ROOT / "links.npz")["edges"]
    if strict:
        agree, conflict, _ = np.load(ROOT / "checks.npy").reshape(-1, 2, 3).sum(1).T
        edges = edges[(agree > 2 * conflict) & (2 * edges[:, 7] > edges[:, 8])]
    for u, v, angle, x, y, z, w, c, n in edges:
        if c < minimum:
            continue
        p = Pose(angle, [x, y, z])
        g[int(u)][int(v)] = p
        g[int(v)][int(u)] = p.inv()
    return g


if __name__ == "__main__":
    build()
