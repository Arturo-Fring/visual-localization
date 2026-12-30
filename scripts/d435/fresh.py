"""Потоковый декодер Relay Fresh на двух картах D435. Вход запросов только RGB."""

import sys

import torch
from base import R, csv, cv, np, out, read, save
from windows import image, root, sites

sys.path.insert(0, "scripts/relay")
from bridge import RoomMapper
from online import Geometry, Localizer, Retrieval
from scipy.spatial import cKDTree
from visual import Pose


def subset(P, ids, mode):
    if mode == "all":
        return ids
    if mode == "even":
        return ids[np.linspace(0, len(ids) - 1, 240).astype(int)]
    assert mode == "wide"
    x = np.column_stack([P[ids, :3, 3], 0.65 * P[ids, :3, 2]])
    dist = np.full(len(x), np.inf)
    idx = []
    for _ in range(240):
        k = dist.argmax()
        idx.append(k)
        dist = np.minimum(dist, ((x - x[k]) ** 2).sum(1))
        dist[k] = -1
    return ids[sorted(idx)]


def build(t, mode):
    loc = Localizer.__new__(Localizer)
    loc.key = "d435"
    loc.maps = sites
    loc.lookup = {}
    loc.mapper = m = RoomMapper.__new__(RoomMapper)
    m.K = R.copy()
    m.K[:2, 2] += 0.5
    m.K[:2] *= 0.75
    m.K[:2, 2] -= 0.5
    cams = []
    refs = []
    links = set()
    for site in sites:
        g = dict(np.load(root / site / "aug.npz"))
        P = np.load(root / site / "basis.npy") @ g["X"]
        keys = read(out / site / "keys.json")
        ids = subset(P, np.flatnonzero(g["L"] == 0), mode)
        lut = {j: k + len(refs) for k, j in enumerate(ids)}
        for i, j in g["pairs"][g["mask"]]:
            if i in lut and j in lut:
                links.add((lut[i], lut[j]))
        for i in ids:
            assert "query" not in keys[i][0]
            ds = np.linalg.norm(P[ids, :3, 3] - P[i, :3, 3], axis=1)
            for k in ds.argsort()[:20]:
                if ds[k] < 1.25:
                    links.add((lut[i], lut[ids[k]]))
            cams.append(P[i])
            refs.append((site, int(i)))
        # Адреса назначаются отдельно, после построения консервативной сетки.
        loc.lookup[site] = (cKDTree(np.empty((0, 2))), np.array([]))
    loc.site = np.array([sites.index(s) for s, i in refs])
    loc.index = a = Retrieval.__new__(Retrieval)
    a.desc = torch.zeros(
        (len(refs), 400, 128 if t == "s" else 64), device="cuda", dtype=torch.float16
    )
    vec = []
    xyz = []
    probes = []
    luma = []
    for k, ((s, i), T) in enumerate(zip(refs, cams)):
        with np.load(root / s / "features" / f"{i}.npz") as f:
            v = f[t + "3"]
            ok = v[:, 2] > 0
            d = f[t + "d"][ok][:400]
            a.desc[k, : len(d)] = torch.as_tensor(d, device="cuda")
            vec.append(f["vec"])
            xyz.append(v[ok][:400] @ T[:3, :3].T)
            probes.append(f["tiles3"] @ T[:3, :3].T)
            luma.append(f["luma"])
    a.vec = torch.tensor(np.stack(vec), device="cuda")
    m.xyz = np.vstack(xyz)
    m.off = np.cumsum([0] + list(map(len, xyz)))
    m.probes = np.stack(probes)
    m.luma = np.stack(luma).astype("f")
    m.inside = np.linalg.norm(m.probes, axis=2) > 0.16
    m.centers = np.stack(cams)[:, :3, 3]
    m.graph = [{i: Pose()} for i in range(len(refs))]
    for i, j in sorted(links):
        m.graph[i][j] = Pose(t=m.centers[j] - m.centers[i])
        m.graph[j][i] = m.graph[i][j].inv()
    loc.address_graph = m.graph
    loc.geo = Geometry(m.graph)
    loc.configure(True)
    loc.transport.surface.probes = [a[b] for a, b in zip(m.probes, m.inside)]
    return loc, refs


@torch.inference_mode()
def run(method, mode, tests):
    t = "s" if method == "s" else "x"
    if method in ("p", "rp"):
        from functools import partial

        import solve
        import track

        solve.estimate = track.estimate = partial(solve.estimate, min_up=0.28)
    loc, refs = build(t, mode)
    index = loc.index
    print(method, mode, len(refs))
    if method in ("r", "rp"):
        embeddings = index.vec
        index.vec = torch.eye(len(refs), device="cuda")
    for test in tests:
        results = []
        for n in ("query_01", "stereo_query"):
            loc.reset()
            frames = list(csv.DictReader((out / n / "frames.csv").open()))
            last = None
            for i in range(0, len(frames), 8 if test in ["single", "sample"] else 1):
                now = float(frames[i]["rgb_original_ms"]) * 0.001
                dt = now - last if last is not None else 1 / 15
                last = now
                if dt > 0.75 or dt <= 0 or test == "single":
                    loc.reset()
                    dt = 1 / 15
                with np.load(root / n / "features" / f"{i}.npz") as f:
                    p = f[t]
                    d = f[t + "d"][:648]
                    v = f["vec"]
                im = cv.resize(image(n, i), (480, 360), interpolation=cv.INTER_AREA)
                gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
                q = torch.zeros(
                    (1, 648, d.shape[1]), device="cuda", dtype=torch.float16
                )
                q[0, : len(d)] = torch.as_tensor(d, device="cuda")
                blank = test == "loss" and 180 <= i < 210
                if blank:
                    q.zero_()
                    v *= 0
                    gray.fill(0)
                embedding = torch.as_tensor(v[None], device="cuda")
                if method in ("r", "rp"):
                    affinity = (
                        (
                            (q[0, :128] @ index.desc[:, :128].transpose(1, 2)).amax(2)
                            - 0.78
                        )
                        .clamp(min=0)
                        .sum(1)
                    )
                    sim = embedding @ embeddings.T
                    match = index.match(sim + 0.3 * affinity.float()[None], q)
                    match["sim"] = sim.gather(1, match["view"].long())
                else:
                    match = index.match(embedding, q)
                m = {k: x[0].cpu().numpy() for k, x in match.items()}
                ranked = loc.site[m["view"]]
                cv.setRNGSeed(42 + i)
                ans = loc.observe(gray, p, m, dt)
                h = loc.prev[0, : loc.size]
                tr = loc.trace
                row = {
                    "seq": n,
                    "i": i,
                    "blank": blank,
                    "top": ranked[0],
                    "lab2": ranked.sum(),
                    "matches": (m["ratio"] < 0.86).sum(1).max(),
                    "branches": len(h),
                    "strongest": max(h[:, 8], default=0),
                    "value": max(tr["score"], default=None),
                    "answer": ans,
                }
                if ans:
                    k = ans["station"]
                    j = tr["winner"]
                    row.update(
                        ref=refs[k][1],
                        rotation=tr["rotation"],
                        leader=h[j] if j is not None else None,
                    )
                results.append(row)
                if i % 200 == 0:
                    print(test, n, i, sum(r["answer"] is not None for r in results))
                if test == "loss" and i >= 300:
                    break
        save(root / f"{method}_{mode}_{test}.json", results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1], sys.argv[2], sys.argv[3:])
