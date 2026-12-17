"""RGB-D survey. A station is an observed keyframe with its own camera coordinates."""

import json
import sys
import time

import networkx as nx
import numpy as np
from inputs import DEPTHS, ROOT, Frames
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from vision import angle, features, lift, match, move, solve


def register(a, b, K):
    x, d = a
    y, e = b
    i, j = match(d, e).T
    # Mutual feature matches get an independent depth check at both ends.
    if len(i) < 9:
        return None
    uv = y[j] @ K.T
    result = solve(x[i], uv[:, :2] / uv[:, 2:], K)
    if result is None:
        return None
    T, keep, _ = result
    good = keep[np.linalg.norm(move(y[j[keep]], T) - x[i[keep]], axis=1) < 0.09]
    if len(good) < 8 or len(good) < 0.12 * len(i):
        return None
    p, q = x[i[good]], y[j[good]]
    u, _, v = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    rigid = np.eye(4)
    rigid[:3, :3] = u @ v
    rigid[:3, 3] = p.mean(0) - rigid[:3, :3] @ q.mean(0)
    if angle(np.linalg.inv(T) @ rigid) > 5:
        return None
    error = np.median(np.linalg.norm(p - move(q, rigid), axis=1))
    return rigid, len(good), float(error), np.c_[i[good], j[good]]


def optimize(graph, initial):
    ii, jj = np.array(list(graph.edges)).T
    measured = np.stack(
        [
            graph[i][j]["T"] if i < j else np.linalg.inv(graph[i][j]["T"])
            for i, j in zip(ii, jj)
        ]
    )
    start = np.c_[
        initial[:, :3, 3], Rotation.from_matrix(initial[:, :3, :3]).as_rotvec()
    ]
    pattern = lil_matrix((len(ii) * 6, start.size))
    for k, (i, j) in enumerate(zip(ii, jj)):
        for vertex in (i, j):
            pattern[6 * k : 6 * k + 6, 6 * vertex : 6 * vertex + 6] = 1

    def unpack(x):
        row = np.vstack([start[0], x.reshape(-1, 6)])
        out = initial.copy()
        out[:, :3, :3] = Rotation.from_rotvec(row[:, 3:]).as_matrix()
        out[:, :3, 3] = row[:, :3]
        return out

    def objective(x):
        poses = unpack(x)
        delta = np.linalg.inv(poses[ii]) @ poses[jj] @ np.linalg.inv(measured)
        return np.c_[
            delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]).as_rotvec()
        ].ravel()

    result = least_squares(
        objective,
        start[1:].ravel(),
        jac_sparsity=pattern.tocsr()[:, 6:],
        loss="soft_l1",
        f_scale=0.025,
        max_nfev=35,
    )
    return unpack(result.x)


def build(site, variant, sensor=Frames):
    begin = time.perf_counter()
    frames = sensor(site)
    frames.alternative = variant
    K = frames.K
    ids = frames.survey(variant == "partial")
    if variant == "thin":
        ids = ids[::3]
    if variant in ("variable", "fixed", "schedule", "no_turn"):
        ids = [
            i
            for k, i in enumerate(ids)
            if k % 11 not in (4, 8)
            for _ in range(4 if k % 13 == 0 else 1)
        ]
    refs = []
    chosen = []
    graph = nx.Graph()
    raw = []
    skipped = []
    feature_cost = 0
    reserve = None
    component_start = 0
    for pos, i in enumerate(ids):
        p, d, cost = features(frames, i, "xfeat")
        feature_cost += cost
        xyz = lift(p, frames.depth(i), K)
        good = (xyz[:, 2] > 0.25) & (xyz[:, 2] < 10)
        if variant == "masked":
            from bank import persons

            good &= ~persons(frames.rgb(i), p)
        ref = (xyz[good], d[good])
        k = len(chosen)
        if k:
            relative = register(refs[-1], ref, K)
            if relative is None and reserve is not None and variant != "fixed":
                last, backup, measurement = reserve
                bridge = register(backup, ref, K)
                if bridge:
                    T, n, err, matches = measurement
                    graph.add_edge(
                        k - 1, k, T=T, n=n, err=err, matches=matches, loop=False
                    )
                    chosen.append(last)
                    refs.append(backup)
                    raw.append(raw[-1] @ T)
                    k += 1
                    relative = bridge
                    reserve = None
            if variant == "fixed" and pos % 3:
                continue
            if variant != "fixed" and relative:
                T, n, _, _ = relative
                skip = (
                    np.linalg.norm(T[:3, 3]) < 0.32
                    and (variant == "no_turn" or angle(T) < 14)
                    and n >= 22
                )
                if variant == "schedule":
                    skip = pos % 3 != 0
                if skip:
                    reserve = (i, ref, relative)
                    continue
        graph.add_node(k)
        accepted = []
        for j in range(k - 1, max(component_start - 1, k - 5), -1):
            result = relative if j == k - 1 else register(refs[j], ref, K)
            if result:
                T, n, err, matches = result
                accepted.append((j, T, n, err, matches))
        if k and not accepted:
            if variant in ("submaps", "thin", "masked", *DEPTHS):
                component_start = k
            else:
                graph.remove_node(k)
                skipped.append(i)
                continue
        reserve = None
        chosen.append(i)
        refs.append(ref)
        raw.append(np.eye(4) if not accepted else raw[accepted[0][0]] @ accepted[0][1])
        for j, T, n, err, matches in accepted:
            graph.add_edge(j, k, T=T, n=n, err=err, matches=matches, loop=False)
    if len(refs) < 3:
        raise ValueError("lost survey")
    # Propose distant loops by appearance. Require a second independent observation.
    means = np.array([d.mean(0) for x, d in refs])
    means -= means.mean(0)
    means /= np.linalg.norm(means, axis=1, keepdims=True).clip(0.0001)
    pairs = set()
    for i, sim in enumerate(means @ means.T):
        for j in np.argsort(-sim)[:9]:
            if abs(i - j) > 4:
                pairs.add(tuple(sorted((i, int(j)))))
    loops = {}
    for i, j in sorted(pairs):
        result = register(refs[i], refs[j], K)
        if result and result[1] >= 15:
            loops[i, j] = result
    for (i, j), (T, n, err, matches) in loops.items():
        for v in (j - 1, j + 1):
            if (i, v) in loops and graph.has_edge(j, v):
                step = graph[j][v]["T"]
                cycle = (
                    np.linalg.inv(loops[i, v][0])
                    @ T
                    @ (step if j < v else np.linalg.inv(step))
                )
                if angle(cycle) < 4 and np.linalg.norm(cycle[:3, 3]) < 0.12:
                    graph.add_edge(i, j, T=T, n=n, err=err, matches=matches, loop=True)
                    break
    raw = np.array(raw)
    poses = raw.copy()
    component = np.zeros(len(raw), int)
    for label, group in enumerate(
        sorted(nx.connected_components(graph), key=len, reverse=True)
    ):
        keys = sorted(group)
        component[keys] = label
        if len(keys) < 2:
            continue
        if variant not in ("submaps", "thin", "masked", *DEPTHS):
            poses = optimize(graph, raw)
            break
        tree = nx.minimum_spanning_tree(graph.subgraph(keys), weight="loop")
        for a, b in nx.bfs_edges(tree, keys[0]):
            T = tree[a][b]["T"]
            poses[b] = poses[a] @ (T if a < b else np.linalg.inv(T))
        local = nx.relabel_nodes(
            graph.subgraph(keys), {v: i for i, v in enumerate(keys)}
        )
        poses[keys] = optimize(local, poses[keys])
    out = ROOT / site / variant
    out.mkdir(exist_ok=True, parents=True)
    links = [
        {
            "i": int(i),
            "j": int(j),
            "T": e["T"].tolist(),
            "inliers": e["n"],
            "residual": e["err"],
            "loop": e["loop"],
            "matches": e["matches"].tolist(),
        }
        for i, j, e in graph.edges(data=True)
    ]
    np.savez(
        out / "map.npz", K=K, ids=chosen, raw=raw, poses=poses, component=component
    )
    info = {
        "components": int(component.max() + 1),
        "site": site,
        "variant": variant,
        "seen": len(ids),
        "selected": len(chosen),
        "skipped": skipped,
        "last": chosen[-1],
        "end": ids[-1],
        "loops": len(loops),
        "accepted": sum(e["loop"] for e in links),
        "feature_seconds": feature_cost,
        "build_cached": time.perf_counter() - begin,
    }
    (out / "links.json").write_text(json.dumps(links))
    (out / "summary.json").write_text(json.dumps(info))
    print({**info, "skipped": len(skipped)}, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        build(*job.split("/"))
