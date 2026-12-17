"""После раскрытия. Сравнение состава банка при едином словаре и покадровом PnP."""

from collections import Counter

import numpy as np
from decisions import choose
from localize import dictionary, verify, vlad
from sensors import Sensor, bank
from sequence import fingerprint, save, stream
from vision import features


def study(dust):
    views = []
    refs = []
    hashes = set()
    if dust:
        # Восемь направлений каждой станции делим по чётности номера.
        frames, queries = [], []
        for name in ("global_ref", "global_query"):
            files = stream(name).files
            for role, group in enumerate([frames, queries]):
                sensor = Sensor("global_dust", bool(role))
                sensor.files = files[role::2]
                sensor.stream = name + ("_odd" if role else "_even")
                group.append(sensor)
    else:
        frames = [Sensor(f"stairs0{i}") for i in [2, 3, 5, 6]]
        queries = [stream("stairs01"), stream("stairs04")]
    for j, f in enumerate(frames):
        ids = list(range(len(f.files))) if dust else f.survey()
        for i, r in zip(ids, bank(f, ids), strict=True):
            views.append((j, i))
            hashes.add(fingerprint(f.rgb(i)))
            refs.append((len(refs), *r[1:]))
    words = dictionary(refs if dust else refs[:167])
    index = np.stack([vlad(r[3], words) for r in refs])
    groups = (
        {"alternating": np.arange(112)}
        if dust
        else {
            "one": np.arange(167),
            "four": np.linspace(0, len(refs) - 1, 167).round().astype(int),
            "full": np.arange(len(refs)),
        }
    )
    rows = []
    for j, q in enumerate(queries):
        for i in range(len(q.files)) if dust else q.queries():
            assert fingerprint(q.rgb(i)) not in hashes
            p, d, _ = features(q, i, "xfeat")
            sim = index @ vlad(d, words)
            cache = {}
            result = {}
            for name, ids in groups.items():
                top = ids[np.argsort(-sim[ids])[:8]]
                hs = []
                for k in top.tolist():
                    if k not in cache:
                        cache[k] = verify(refs[k], p, d, q.K, 0, sim[k])
                    if cache[k]:
                        hs.append(cache[k])
                lead = choose(hs)
                result[name] = [top, [[h["j"], h["T"], h is lead] for h in hs]]
            rows.append((j, i, result))
    save("angles" if dust else "repeat", rows)
    # Эталонные позы появляются только после фиксации решений.
    from evaluate import truth
    from score import label
    from sequence_score import targets

    if dust:
        T, Q = targets(
            "global_query",
            {"site": "global_ref", "rows": [{"i": i} for i in range(112)]},
            {},
        )
        ref = [T[::2], Q[::2]]
        query = [T[1::2], Q[1::2]]
    else:
        ref = [truth(f, range(500)) for f in frames]
        query = [truth(f, range(500)) for f in queries]
    T = np.array([ref[j][i] for j, i in views])
    stats = {}
    for j, i, result in rows:
        q = query[j][i]
        for name, (top, hs) in result.items():
            a = stats.setdefault(
                name if dust else name + "_" + queries[j].site,
                Counter(answer=0, ok=0, gross=0),
            )
            ids = groups[name]
            close = (np.linalg.norm(T[:, :3, 3] - q[:3, 3], axis=1) <= 2) & (
                T[:, :3, 2] @ q[:3, 2] >= np.cos(np.deg2rad(45.01))
            )
            a.update(n=1, direction=int(close[ids].any()), found=int(close[top].any()))
            good = False
            for k, t, selected in hs:
                ok, bad = label(np.linalg.inv(q) @ T[k] @ t)
                good |= ok
                if selected:
                    a.update(answer=1, ok=int(ok), gross=int(bad))
            a["available"] += int(good)
    print(stats, flush=True)
    return stats


def join_sessions():
    """Перенос локальных систем по нескольким разным парам RGB-D станций."""
    import time

    import networkx as nx
    from chain import estimate
    from passive import Observations
    from reconstruct import tree
    from rigid import image
    from sequence import build, replay
    from vision import angle

    start = time.perf_counter()
    parts = [build(f"stairs0{i}") for i in [2, 3, 5, 6]]
    frames = [Sensor(f"stairs0{i}") for i in [2, 3, 5, 6]]
    ids = np.linspace(0, 667, 167).round().astype(int)
    refs, patches, hashes, files, poses, comp = [], [], [], [], [], []
    for k, index in enumerate(ids):
        a, b = divmod(index, 167)
        obs, m = parts[a]
        refs.append((k, *obs.refs[b][1:]))
        patches.append(obs.templates[b])
        hashes.append(m["hashes"][b])
        files.append((frames[a], int(m["ids"][b])))
        poses.append(obs.P[b])
        comp.append(int(a * 167 + obs.components[b]))
    poses = np.stack(poses)
    comp = np.unique(comp, return_inverse=True)[1]
    code = parts[0][0].code
    index = np.stack([vlad(r[3], code) for r in refs])
    K = frames[0].K
    meta = {
        "K": K,
        "ids": [i for _, i in files],
        "sessions": [s.site for s, _ in files],
        "hashes": hashes,
    }

    def run(tag, P, C):
        model = Observations(K, refs, patches, P, C, encoder=(code, index))
        replay(
            tag,
            ["stairs01", "stairs04"],
            prepared=(
                model,
                dict(
                    **meta,
                    P=P,
                    components=C,
                    bytes=model.bytes,
                    seconds=time.perf_counter() - start,
                ),
            ),
        )

    run("split", poses, comp)
    graph = nx.Graph()
    graph.add_nodes_from(range(max(comp) + 1))
    sim = index @ index.T

    def geometry(j):
        return refs[j][4], refs[j][3], refs[j][2]

    for a in graph:
        for b in range(a + 1, len(graph)):
            left, right = np.where((comp[:, None] == a) & (comp[None, :] == b))
            proposed = []
            used = set()
            for k in np.argsort(-sim[left, right]):
                i, j = int(left[k]), int(right[k])
                if i in used or j in used:
                    continue
                used.update([i, j])
                h = estimate(
                    geometry(i), geometry(j), image(*files[i]), image(*files[j]), K
                )
                if h["ok"]:
                    proposed.append((poses[i] @ h["T"] @ np.linalg.inv(poses[j]), i, j))
                if len(used) >= 24:
                    break
            if len(proposed) < 3:
                continue

            def votes(x, proposed=proposed):
                delta = np.linalg.inv(x[0]) @ np.stack([v[0] for v in proposed])
                return sum(
                    np.linalg.norm(t[:3, 3]) <= 0.25 and angle(t) <= 10 for t in delta
                )

            best = max(proposed, key=votes)
            if votes(best) >= 3 and 2 * votes(best) > len(proposed):
                graph.add_edge(
                    a, b, T=best[0], kind="loop", votes=votes(best), pair=best[1:]
                )
    P, C, _ = tree(graph)
    meta["bridges"] = [
        (i, j, h["votes"], h["pair"]) for i, j, h in graph.edges(data=True)
    ]
    print(meta["bridges"], flush=True)
    run("joined", P[comp] @ poses, C[comp])


if __name__ == "__main__":
    from score import write

    write("resurvey", {**study(False), **study(True)})
    join_sessions()
