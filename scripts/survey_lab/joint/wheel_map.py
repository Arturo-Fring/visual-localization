"""Обследование с постоянным курсом. Вход — RGB-D, калибровка и группы кадров."""

import json
import sys
import time
from functools import lru_cache

import cv2
import networkx as nx
import numpy as np
from decisions import choose
from inputs import Frames
from localize import dictionary, vlad
from passive import Geometry, Observations, Passive, compact, patch, rank, select
from robot_profiles import CAMERA, profile
from sensors import B, reference
from transport import orientation as rig
from vision import features, lift, match

ROOT = B / "wheel"


class Wheel(Frames):
    site = "wheel"
    stream = None

    def __init__(self, query=False):
        self.query = query
        self.base = ROOT / ("query" if query else "rgb")
        self.files = sorted(self.base.glob("*.png"))
        f = 240 / np.tan(np.deg2rad(40))
        self.K = np.array([[f, 0, 239.5], [0, f, 179.5], [0, 0, 1.0]])
        self.rots = np.stack(
            [rig(j * np.pi / 3, 0.27 if j < 6 else np.pi / 2) for j in range(7)]
        )
        self.n = int(np.load(ROOT / "sensor.npz")["n"])
        if not query:
            assert len(self.files) == self.n * 6

        self.depths = lru_cache(2)(self._depths)

    def _depths(self, i):
        if self.query:
            raise PermissionError("Только RGB")
        return np.load(ROOT / "z" / f"{i:06}.npy").astype("f") * 0.001

    def depth(self, i):
        return self.depths(i // 6)[i % 6]


def records(f, ids):
    for i in ids:
        x, d, p = reference(f, i)
        yield (i, False, p, d, x)


def register(a, b, guard=True):
    # В одной ориентации пары дают гипотезы сдвига в осях установки.
    parts = []
    for k in range(6):
        x, d = a[k]
        y, e = b[k]
        u, v = match(d, e).T
        if len(u):
            visible = (x[u, 2] > -CAMERA + 0.18) & (y[v, 2] > -CAMERA + 0.18)
            parts.append(np.c_[x[u] - y[v], np.full(len(u), k), visible])
    if not parts:
        return
    measurements = np.vstack(parts)
    delta = measurements[:, :3]
    if len(delta) < 10:
        return
    if guard:
        # Вклад совпадающих пикселей повторяющейся поверхности подавляем до выбора моды.
        keep = np.linalg.norm(delta, axis=1) > 0.25
        measurements, delta = measurements[keep], delta[keep]
        if len(delta) < 10:
            return
    # Выбор моды и уточнение устойчивой медианой.
    bins = np.rint(delta / 0.12).astype(np.int32)
    values, counts = np.unique(bins, axis=0, return_counts=True)
    seed = values[counts.argmax()] * 0.12
    for radius in (0.18, 0.10, 0.07):
        use = np.linalg.norm(delta - seed, axis=1) < radius
        if use.sum() < 10:
            return
        seed = np.median(delta[use], axis=0)
    count = int(use.sum())
    votes = np.bincount(measurements[use, 3].astype(int), minlength=6)
    if count < 14 or (votes >= 3).sum() < 2 or np.linalg.norm(seed) > 7:
        return
    if guard and measurements[use, 4].sum() < 6:
        return
    return seed, count


def solve(g):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    P = np.zeros((len(g), 3))
    C = np.empty(len(g), int)
    groups = sorted(nx.connected_components(g), key=len, reverse=True)
    tree = nx.maximum_spanning_tree(g, weight="votes")
    for k, ids in enumerate(groups):
        C[list(ids)] = k
        for a, b in nx.bfs_edges(tree, min(ids)):
            P[b] = P[a] + g[a][b]["t"] * (1 if b > a else -1)
    pairs = np.array(sorted((min(a, b), max(a, b)) for a, b in g.edges))
    if not len(pairs):
        return P, C
    a, b = pairs.T
    z = np.stack([g[i][j]["t"] for i, j in pairs])
    mass = np.sqrt([g[i][j]["votes"] for i, j in pairs])
    fixed = np.ones(len(g), bool)
    fixed[[min(ids) for ids in groups]] = False
    A = coo_matrix(
        (np.tile([-1, 1], len(a)), (np.repeat(np.arange(len(a)), 2), pairs.ravel())),
        shape=(len(a), len(g)),
    ).tocsr()[:, fixed]
    for _ in range(6):
        e = P[b] - P[a] - z
        weight = mass / (1 + (e**2).sum(1) / 0.08**2)
        W = A.T.multiply(weight)
        P[fixed] = spsolve((W @ A).tocsc(), W @ z)
    return P, C


def consistent(a, b, t, f):
    """Проверка стен и свободных лучей независимо от дескрипторов."""
    from rigid import project

    hit = conflict = total = 0
    for (x, _), (_, z), r in zip(a, b, f.rots[:6], strict=True):
        p = (x - t) @ r.T
        _, _, d, ok = project(p, z, f.K)
        ok &= x[:, 2] > -CAMERA + 0.18
        delta = p[ok, 2] - d[ok]
        total += len(delta)
        hit += (abs(delta) < 0.10).sum()
        conflict += (delta < -0.15).sum()
    return hit >= 20 and conflict <= 0.12 * total


def build(raw=False):
    t = time.perf_counter()
    f = Wheel()
    cached = ROOT / "index.npz"
    words = (
        np.load(cached)["code"]
        if cached.exists()
        else dictionary(list(records(f, range(0, len(f.files), 11))))
    )
    data = []
    index = []
    for i, r in enumerate(records(f, range(len(f.files)))):
        index.append(vlad(r[3], words))
        data.append((r[4][:192] @ f.rots[i % 6], r[3][:192]))
    index = np.stack(index)
    np.savez(ROOT / "index.npz", index=index, code=words)

    @lru_cache(28)
    def depth(k):
        return [(None, z) for z in f.depths(k)[:6]]

    sim = sum(index[k::6] @ index[k::6].T for k in range(6)) / 6
    g = nx.Graph()
    g.add_nodes_from(range(f.n))
    pairs = {
        (min(i, j), max(i, j))
        for i, row in enumerate(sim)
        for j in np.argsort(-row)[1:13].tolist()
        if i != j
    }
    if not raw:
        for k in range(6):
            sub = index[k::6] @ index[k::6].T
            pairs.update(
                (min(i, j), max(i, j))
                for i, row in enumerate(sub)
                for j in np.argsort(-row)[1:4].tolist()
                if i != j
            )
    for i, j in sorted(pairs):
        ans = register(data[6 * i : 6 * i + 6], data[6 * j : 6 * j + 6], not raw)
        if ans and (
            raw
            or (
                consistent(data[6 * i : 6 * i + 6], depth(j), ans[0], f)
                and consistent(data[6 * j : 6 * j + 6], depth(i), -ans[0], f)
            )
        ):
            g.add_edge(i, j, t=ans[0], votes=ans[1])
    P, C = solve(g)
    wrong = [
        (i, j)
        for i, j, h in g.edges(data=True)
        if np.linalg.norm(P[j] - P[i] - h["t"]) > 0.2
    ]
    g.remove_edges_from(wrong)
    P, C = solve(g)
    np.savez(
        ROOT / ("raw.npz" if raw else "map.npz"),
        P=P,
        C=C,
        edges=list(g.edges),
        proposals=len(pairs),
        rejected=len(wrong),
        seconds=time.perf_counter() - t,
    )
    print(
        "map",
        len(pairs),
        len(g.edges),
        len(wrong),
        len(set(C)),
        np.bincount(C)[:10],
        round(time.perf_counter() - t),
        flush=True,
    )


def localize(weights, version="map"):
    t = time.perf_counter()
    f, q = Wheel(), Wheel(True)
    m = geometry(version)
    groups = np.load(ROOT / "sensor.npz")["group"]
    assert len(groups) == len(q.files)
    P, components = cameras(f, m)
    enc = np.load(ROOT / "index.npz")
    refs = list(records(f, range(len(P))))
    samples = [patch(f.rgb(i), f.depth(i), f.K) for i in range(len(P))]
    obs = Observations(
        f.K, refs, samples, P, components, encoder=(enc["code"], enc["index"])
    )
    model = Passive(obs, weights)
    rows = []
    load = time.perf_counter() - t
    for i, k in enumerate(groups):
        if k < 2 or k != groups[i - 1]:
            model.reset()
        img = q.rgb(i)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        p, d, _ = features(q, i, "xfeat")
        top, hs = obs.search(gray, (p, d))
        order = rank(hs, weights)
        h, trace = model.decide(gray, p, order, 0.72)
        rows.append(
            {
                "top": top,
                "h": [compact(a) for a in hs],
                "pnp": compact(choose(hs)),
                "single": compact(select(obs, order)[0]),
                "fresh": compact(h),
                "reason": trace["reason"],
            }
        )
        if i % 500 == 0:
            print("RGB", i, round(time.perf_counter() - t), flush=True)
    out = {
        "rows": rows,
        "bytes": obs.bytes,
        "load": load,
        "seconds": time.perf_counter() - t,
    }
    dest = "answers.json" if version == "map" else f"answers_{version}.json"
    (ROOT / dest).write_text(
        json.dumps(out, default=lambda v: v.tolist(), allow_nan=False)
    )


def dense():
    """Второй контроль всех связей с независимыми лучами между ключевыми точками."""
    f = Wheel()
    m = dict(np.load(ROOT / "map.npz"))
    P = m["P"]
    # Разреженная глубина и яркость через 5 пикселей. Сравнение в обе стороны.
    y, x = np.mgrid[2:360:5, 2:480:5]
    rays = np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ np.linalg.inv(f.K).T
    z = np.empty((f.n, 6, *x.shape), "f")
    color = np.empty_like(z, dtype="u1")
    for a in range(f.n):
        z[a] = f.depths(a)[:6, y, x]
        for k in range(6):
            color[a, k] = cv2.imread(str(f.files[6 * a + k]), 0)[y, x]

    def rays_check(a, b, t):
        count = conflict = hit = photo = 0
        for k, r in enumerate(f.rots[:6]):
            d = z[a, k].ravel()
            p = (rays * d[:, None] - r @ t) @ f.K.T
            u, v = np.rint((p[:, :2] / p[:, 2:].clip(0.1) - 2) / 5).astype(int).T
            use = (
                (d > 0.25)
                & (d < 9)
                & (p[:, 2] > 0.25)
                & (p[:, 2] < 9)
                & (u >= 0)
                & (u < x.shape[1])
                & (v >= 0)
                & (v < x.shape[0])
            )
            sample = (v[use], u[use])
            depth = z[b, k][sample]
            delta = p[use, 2] - depth
            valid = depth > 0.25
            good = valid & (abs(delta) < 0.12)
            count += valid.sum()
            conflict += (valid & (delta < -0.2)).sum()
            hit += good.sum()
            photo += (
                good
                & (
                    abs(color[a, k].ravel()[use].astype(float) - color[b, k][sample])
                    < 28
                )
            ).sum()
        return np.array([count, conflict, hit, photo])

    graph = nx.Graph()
    graph.add_nodes_from(range(f.n))
    evidence = []
    for a, b in m["edges"]:
        t = P[b] - P[a]
        n, bad, good, rgb = rays_check(a, b, t) + rays_check(b, a, -t)
        evidence.append([n, bad, good, rgb])
        if n >= 1000 and bad < 0.06 * n and good > 0.55 * n and rgb > 0.35 * n:
            graph.add_edge(int(a), int(b))
    # Сдвиги уже согласованы, меняется только связность. Новых рёбер не добавляем.
    C = np.empty(len(P), int)
    for k, ids in enumerate(
        sorted(nx.connected_components(graph), key=len, reverse=True)
    ):
        C[list(ids)] = k
    np.savez(ROOT / "checked.npz", P=P, C=C, edges=list(graph.edges), evidence=evidence)
    print("dense", len(graph.edges), len(set(C)), np.bincount(C)[:10])


def physical():
    """Проверяем след колёс и объём корпуса по RGB-D двух концов хорды."""
    from collections import Counter

    from scipy.spatial import cKDTree

    f = Wheel()
    m = np.load(ROOT / "map.npz")
    P, C = m["P"], m["C"]
    body = profile("wheel")
    half = body["side"] / 2 + body["gap"]
    grid = np.array([[x, y, 0] for x in (-half, 0, half) for y in (-half, 0, half)])
    slope = np.tan(np.deg2rad(body["slope"]))
    y, x = np.mgrid[2:360:5, 2:480:5]
    uv = np.c_[x.ravel(), y.ravel()]
    clouds = []
    for i in range(f.n):
        z = f.depths(i)
        points = np.vstack(
            [lift(uv, d, f.K) @ r for d, r in zip(z, f.rots, strict=True)]
        )
        use = (
            (points[:, 2] < 1.2)
            & (points[:, 2] > -2)
            & (np.linalg.norm(points, axis=1) < 4)
            & (np.linalg.norm(points, axis=1) > 0.1)
        )
        p = points[use]
        clouds.append(
            p[
                np.unique(np.rint(p / 0.045).astype(int), axis=0, return_index=True)[1]
            ].astype("f")
        )

    def inspect(a, b):
        d = P[b] - P[a]
        length = np.linalg.norm(d[:2])
        if abs(d[2]) > slope * length + 0.02:
            return "slope"
        pts = np.vstack([clouds[a], clouds[b] + d])
        floor = np.linspace(
            np.array([0, 0, -CAMERA]),
            d - [0, 0, CAMERA],
            max(3, int(np.ceil(length / 0.10)) + 1),
        )
        # Привязка опоры к направляющей по ближайшим измерениям в XYZ.
        probes = floor[:, None, :] + grid
        tree = cKDTree(pts)
        gap, j = tree.query(probes)
        if (gap > 0.135).any():
            return "missing"
        contact = pts[j]
        fit = np.linalg.pinv(np.c_[grid[:, :2], np.ones(9)])
        coeff = contact[:, :, 2] @ fit.T
        estimate = coeff @ np.c_[grid[:, :2], np.ones(9)].T
        if abs(contact[:, :, 2] - estimate).max() > body["step"]:
            return "rough"
        if np.linalg.norm(coeff[:, :2], axis=1).max() > slope:
            return "slope"
        if abs(np.diff(coeff[:, 2])).max() > slope * length / (len(floor) - 1) + 0.012:
            return "step"
        # Пробы видимых препятствий над плоскостью под корпусом.
        u, v = cKDTree(floor[:, :2]).query(pts[:, :2])
        ids = np.where(u <= np.sqrt(2) * half + 0.05)[0]
        if len(ids):
            delta = pts[ids, :2] - floor[v[ids], :2]
            level = coeff[v[ids], 2] + (delta * coeff[v[ids], :2]).sum(1)
            dz = pts[ids, 2] - level
            if (
                (np.abs(delta).max(1) <= half + 0.05)
                & (dz > body["clearance"])
                & (dz < body["height"])
            ).any():
                return "obstacle"
        return "ok"

    candidates = sorted((a, b) for a, b in cKDTree(P).query_pairs(3.8) if C[a] == C[b])
    reasons = [inspect(a, b) for a, b in candidates]
    np.savez(ROOT / "support.npz", pairs=candidates, reasons=reasons)
    print(Counter(reasons), flush=True)


def clearance():
    """Положительное свидетельство свободного объёма от соседних RGB-D станций."""
    m = np.load(ROOT / "checked.npz")
    P, C = m["P"], m["C"]
    s = np.load(ROOT / "support.npz")
    f = Wheel()
    body = profile("wheel")
    half = body["side"] / 2 + body["gap"]
    grid = np.array(
        [
            [x, y, z]
            for x in (-half, 0, half)
            for y in (-half, 0, half)
            for z in (body["clearance"] + 0.03, 0.3, 0.5, body["height"] - 0.02)
        ]
    )
    # Заранее строим пирамиду Z для проверки промежуточного объёма.
    Z = np.empty((f.n, 7, 90, 120), "u2")
    for j in range(len(P)):
        Z[j] = np.rint(f.depths(j)[:, 2::4, 2::4] * 1000).astype("u2")

    def check(a, b):
        d = P[b] - P[a]
        path = np.linspace(P[a], P[b], int(np.ceil(np.linalg.norm(d) / 0.065)) + 1)
        samples = (path[:, None, :] + grid).reshape(-1, 3) - [0, 0, CAMERA]
        nearest = np.linalg.norm(P - path.mean(0), axis=1)
        nearest[C != C[a]] = np.inf
        cameras = np.argsort(nearest)[:8]
        votes = np.zeros(len(samples), int)
        for i in cameras:
            if nearest[i] > 4:
                break
            rays = samples - P[i]
            view = (rays @ f.rots[:, 2].T).argmax(1)
            p = np.einsum("nij,nj->ni", f.rots[view], rays) @ f.K.T
            u, v = np.rint((p[:, :2] / p[:, 2:].clip(0.01) - 2) / 4).astype(int).T
            valid = (p[:, 2] > 0.07) & (u >= 0) & (u < 120) & (v >= 0) & (v < 90)
            votes[valid] += Z[i, view[valid], v[valid], u[valid]] > 1000 * (
                p[valid, 2] + 0.025
            )
        return [
            (votes == 0).mean(),
            (votes < 2).mean(),
            (votes.reshape(len(path), -1) == 0).mean(1).max(),
        ]

    pairs = np.array(
        [
            (a, b)
            for (a, b), reason in zip(s["pairs"], s["reasons"], strict=True)
            if reason == "ok" and C[a] == C[b]
        ]
    )
    scores = np.array([check(a, b) for a, b in pairs])
    np.savez(ROOT / "free.npz", pairs=pairs, scores=scores)
    print("free", np.percentile(scores, [0, 25, 50, 75, 90, 100], axis=0))


def reconnect():
    """Восстановление швов только по двум непересекающимся парам камер."""
    m = np.load(ROOT / "map.npz")
    d = np.load(ROOT / "checked.npz")
    C = d["C"].copy()
    g = nx.Graph()
    g.add_nodes_from(range(len(C)))
    g.add_edges_from(d["edges"].tolist())
    # Все смещения в исходной компоненте уже совместно согласованы. Дополнительный
    # контроль — ни одна общая станция не должна объяснять весь шов.
    while True:
        candidates = {}
        for i, j in m["edges"]:
            if C[i] != C[j]:
                candidates.setdefault(tuple(sorted((C[i], C[j]))), []).append(
                    (int(i), int(j))
                )
        old = len(g.edges)
        for group in candidates.values():
            if any(
                not set(first).intersection(second)
                for first in group
                for second in group
            ):
                g.add_edges_from(group)
        if len(g.edges) == old:
            break
        for k, ids in enumerate(
            sorted(nx.connected_components(g), key=len, reverse=True)
        ):
            C[list(ids)] = k
    np.savez(ROOT / "linked.npz", P=m["P"], C=C, edges=list(g.edges))
    print("linked", len(g.edges), len(set(C)), np.bincount(C)[:10])


def review(version="map"):
    """Ориентиры, совпадающие с независимым видом соседней станции по дескриптору и XYZ."""
    f = Wheel()
    m = np.load(ROOT / (version + ".npz"))
    P, C = m["P"], m["C"]
    seen = np.zeros((6 * len(P), 192), bool)
    refs = []
    for i, r in enumerate(records(f, range(6 * f.n))):
        refs.append((r[4][:192] @ f.rots[i % 6] + P[i // 6], r[3][:192]))
    for a, b in m["edges"]:
        for k in range(6):
            i, j = 6 * a + k, 6 * b + k
            x, d = refs[i]
            y, e = refs[j]
            u, v = match(d, e).T
            use = np.linalg.norm(x[u] - y[v], axis=1) < 0.08
            seen[i, u[use]] = True
            seen[j, v[use]] = True
    count = seen.sum(1)
    priority = np.argsort(count, kind="stable")
    with (ROOT / "review.csv").open("w") as out:
        print("station,component,yaw_deg,stable,action", file=out)
        for i in priority:
            j = i // 6
            action = (
                "bridge"
                if (C == C[j]).sum() == 1
                else "repeat"
                if count[i] < 12
                else "check"
                if count[i] < 32
                else "supported"
            )
            print(j, C[j], 60 * (i % 6), count[i], action, sep=",", file=out)
    np.save(ROOT / "stable.npy", count)


def geometry(version):
    return dict(
        np.load(ROOT / (("checked" if version == "free" else version) + ".npz"))
    )


def network(version="map"):
    s = np.load(ROOT / "support.npz")
    m = geometry(version)
    P, C = m["P"], m["C"]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(P)))
    pairs = s["pairs"][s["reasons"] == "ok"]
    if version == "free":
        proof = np.load(ROOT / "free.npz")
        pairs = proof["pairs"][proof["scores"][:, 0] == 0]
    for a, b in pairs:
        if C[a] != C[b]:
            continue
        graph.add_edge(int(a), int(b), length=float(np.linalg.norm(P[a] - P[b])))
    return graph


def address(h, m):
    """Ближайшая станция в своей компоненте. Z сохраняется."""
    j = h["j"] // 6
    xyz = m["P"][j] + rig(h["j"] % 6 * np.pi / 3, 0.27).T @ np.array(h["T"])[:3, 3]
    ids = np.flatnonzero(m["C"] == m["C"][j])
    return int(ids[np.linalg.norm(m["P"][ids] - xyz, axis=1).argmin()])


def route(query, target, version="checked"):
    h = json.loads((ROOT / "answers.json").read_text())["rows"][query]["fresh"]
    return plan(h, target, version)


def plan(h, target, version="checked"):
    m = geometry(version)
    if h is None:
        return {"reason": "unknown"}
    start = address(h, m)
    graph = network(version)
    if target not in graph:
        raise ValueError(f"Нет станции {target}")
    if not nx.has_path(graph, start, target):
        return {"reason": "disconnected", "start": start}
    distance, path = nx.single_source_dijkstra(graph, start, target, weight="length")
    return {"start": start, "meters": distance, "path": path}


def cameras(f, m):
    P = np.tile(np.eye(4), (len(f.files), 1, 1))
    P[:, :3, 3] = np.repeat(m["P"], 6, axis=0)
    P[:, :3, :3] = np.tile(f.rots[:6].transpose(0, 2, 1), (f.n, 1, 1))
    return P, np.repeat(m["C"], 6)


class WheelGuide(Geometry):
    """Поток RGB без предвычисленных запросов. Загружаем только выбранные опоры."""

    def __init__(self, weights, version="checked"):
        self.f = Wheel()
        self.version = version
        self.K = self.f.K
        super().__init__(*cameras(self.f, geometry(version)))
        with np.load(ROOT / "index.npz") as enc:
            self.code, self.index = enc["code"], enc["index"]
        self.refs = Lazy(lambda i: next(records(self.f, [i])))
        self.templates = Lazy(lambda i: patch(self.f.rgb(i), self.f.depth(i), self.K))
        self.model = Passive(self, weights, renew="fallback")

    search = Observations.search

    def step(self, image, dt, target):
        h, trace = self.model.step(image, dt)
        return dict(
            plan(h, target, self.version),
            decision=trace["reason"],
            view=h["j"] if h else None,
        )


class Lazy:
    """Небольшой кэш с доступом по номеру вида."""

    def __init__(self, load):
        self.load = lru_cache(64)(load)

    def __getitem__(self, i):
        return self.load(int(i))


if __name__ == "__main__":
    if sys.argv[1] == "route":
        print(route(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]))
    elif sys.argv[1] == "guide":
        from pathlib import Path

        guide = WheelGuide(json.loads(Path(sys.argv[2]).read_text())["all"])
        rgb = cv2.imread(sys.argv[3])
        if rgb is None:
            raise OSError(sys.argv[3])
        print(guide.step(rgb, 0.5, int(sys.argv[4])))
    elif sys.argv[1] == "predict":
        from pathlib import Path

        localize(json.loads(Path(sys.argv[2]).read_text())["all"], *sys.argv[3:])
    else:
        {
            "build": build,
            "raw": lambda: build(True),
            "physical": physical,
            "review": review,
            "dense": dense,
            "link": reconnect,
            "free": clearance,
        }[sys.argv[1]]()
