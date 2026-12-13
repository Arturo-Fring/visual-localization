"""Оценщик. Только здесь привязываем позы к системе мира для проверки."""

import itertools
import json
import sys

import numpy as np
from inference import decide, posterior
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from workspace import KNOWN, MODES, ROOT, clips, sites


def alignment(root, site):
    h = root / "topology" / site
    f = np.load(h / "frame.npz")
    actual = np.load(ROOT / "atlas" / site / "eval/survey.npy")[f["ids"]]
    x = f["xyz"][:, :2]
    y = actual[:, :2]
    u, _, v = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    r = u @ v
    t = y.mean(0) - x.mean(0) @ r
    err = np.linalg.norm(x @ r + t - y, axis=1)
    return r, t, err


def inspect_routes(root, site):
    h = root / "topology" / site
    r, t, err = alignment(root, site)
    graph = json.loads((h / "graph.json").read_text())
    source = np.load(ROOT / site / "nav.npz")
    d = source["d"]
    origin = np.load(h / "frame.npz")["origin"]
    n = len(graph["parts"])

    def clear(path):
        pts = np.asarray(path) * 0.1 + origin
        samples = np.vstack([pts, (pts[1:] + pts[:-1]) * 0.5])
        ij = np.rint((samples @ r + t - source["origin"]) / source["step"]).astype(int)
        if (ij < 0).any() or (ij >= d.shape).any():
            return 0.0
        return float(d[tuple(ij.T)].min())

    costs = np.zeros((n, n))
    lookup = {}
    safe = {}
    for link in graph["links"]:
        a, b = link["a"], link["b"]
        costs[a, b] = costs[b, a] = 0.1 * (len(link["path"]) - 1)
        lookup[a, b] = link["path"]
        lookup[b, a] = link["path"][::-1]
        safe[a, b] = safe[b, a] = clear(link["path"])
    dist, prev = dijkstra(csr_matrix(costs), return_predecessors=True)
    pairs = np.column_stack(np.where(np.triu(np.isfinite(dist), 1)))
    rows = []
    for a, b in pairs:
        chain = [int(b)]
        while chain[-1] != a:
            chain.append(int(prev[a, chain[-1]]))
        chain.reverse()
        edges = list(itertools.pairwise(chain))
        rows.append((float(dist[a, b]), min(safe[e] for e in edges), chain))
    rows.sort(reverse=True)
    best = next((v for v in rows if v[1] >= 0.45), rows[0] if rows else (0, 0, []))
    path = [ij for e in zip(best[2][:-1], best[2][1:], strict=True) for ij in lookup[e]]
    np.savez(
        h / "route.npz", cost=costs, path=np.array(path).reshape(-1, 2), nodes=best[2]
    )
    return {
        "centres": len(err),
        "ate": np.percentile(err, [50, 90, 100]).tolist(),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "places": len(graph["nodes"]),
        "parts": n,
        "edges": len(graph["links"]),
        "routes": len(rows),
        "possible": n * (n - 1) // 2,
        "clear_routes": sum(s >= 0.45 for _, s, _ in rows),
        "longest_clear": best[0] if best[1] >= 0.45 else 0.0,
        "min_clearance": best[1],
    }


def truth(root, split):
    result = {}
    diag = {}
    for index, s in enumerate(sites(split)):
        a = np.load(ROOT / split / s / "eval/poses.npy")
        if s not in KNOWN:
            result[s] = np.tile([-1, 0.0, 0.0, -1, 0.0, -1.0, -1.0], (len(a), 1))
            continue
        r, t, _ = alignment(root, s)
        h = root / "topology" / s
        f = np.load(h / "frame.npz")
        xy = (a[:, :2] - t) @ r.T
        yaw = a[:, 3] - np.arctan2(r[0, 1], r[0, 0])
        ij = np.rint((xy - f["origin"]) / 0.1).astype(int)
        labels = np.load(h / "regions.npz")["labels"]
        sel = (ij >= 0).all(1) & (ij < labels.shape).all(1)
        place = np.full(len(a), -1)
        place[sel] = labels[tuple(ij[sel].T)]
        p = root / "field" / s
        tab = np.load(p / "features.npz")
        forecast = np.load(p / "forecast2.npz")["full_trees"]
        gap, idx = cKDTree(tab["centers"][:, :2]).query(xy)
        value = forecast[idx, np.rint(yaw * 32 / (2 * np.pi)).astype(int) % 32]
        result[s] = np.c_[np.full(len(a), index), xy, place, yaw, value, gap]
        diag[s] = inspect_routes(root, s)
    return np.array([result[s][i] for block in clips(split) for s, i in block]), diag


def load_replay(folder):
    result = {}
    for path in sorted(folder.glob("clip??.npz")):
        with np.load(path) as a:
            for k in a.files:
                result.setdefault(k, []).append(a[k])
    assert len(result["m"]) == len(clips(folder.name))
    return {k: np.concatenate(v) for k, v in result.items()}


def answers(z, folder):
    m = z["m"]
    ids = np.arange(len(m))

    def output(j, prob):
        sel = m[ids, j]
        return np.c_[
            sel[:, [1, 4, 2, 3, 0]],
            np.where((sel[:, 9] >= 0) & (sel[:, 0] > 0), prob, 0.0),
        ]

    for k, key in enumerate(("base", *MODES)):
        v = z["direct"][:, :, k]
        yield key, v[ids, v[:, :, 4].argmax(1)]
    yield "HLoc", np.load(folder / "hloc.npy")[:, :6]
    if (folder / "xu20.npz").exists():
        yield "Xu20Topo", np.load(folder / "xu20.npz")["answers"]
    for mode in ("flat", "one", "flow"):
        w, _ = posterior(z["x"], m, mode, np.load(".lab/dust2/lattice/paths.npz")[mode])
        j, p = decide(m, w)
        yield mode, output(j, p)
    yield "frozen", output(z["j"], z["confidence"])
    if (folder / "adapt.npz").exists():
        for key, value in dict(np.load(folder / "adapt.npz")).items():
            yield key, value


def measures(y, dec, dt, split):
    known = y[:, 3] >= 0
    unknown = y[:, 0] < 0
    take = dec[:, 5] >= 0.8
    same = dec[:, 0] == y[:, 0]
    dist = np.linalg.norm(dec[:, 2:4] - y[:, 1:3], axis=1)
    gross = take & (~same | (dist > 2))
    addr = take & known & same & (dec[:, 1] == y[:, 3])
    ok = addr & (dist <= 0.25)
    precise = take & same & (dist <= 0.25)
    groups = clips(split)
    dark = np.array(
        [
            i // 120 in (1, 6) and 53 <= i % 120 < 68
            for block in groups
            for _, i in block
        ]
    )

    def counts(mask):
        return {
            key: int((v & mask).sum())
            for key, v in {
                "known": known,
                "issued": take,
                "address": addr,
                "joint": ok,
                "xy25": precise,
                "gross": gross,
                "gross_inside": gross & known,
                "false_map": take & ~same,
                "off": take & ~known & ~unknown,
                "unknown": take & unknown,
                "miss": known & ~take,
                "dark": take & dark,
                "high_bad": take & ~ok & (dec[:, 5] >= 0.95),
                "high": take & (dec[:, 5] >= 0.95),
            }.items()
        }

    report = counts(np.ones(len(y), bool))
    report["by_site"] = {s: counts(y[:, 0] == i) for i, s in enumerate(KNOWN)}
    report["clips"] = [
        counts(np.arange(len(y)) // 120 == i) for i in range(len(groups))
    ]
    cut = np.array(
        [
            t == 0 or block[t - 1] != (s, i - 1)
            for block in groups
            for t, (s, i) in enumerate(block)
        ]
    )
    starts = np.flatnonzero(known & (cut | ~np.roll(known, 1)))
    ends = np.flatnonzero(known & np.roll(cut | ~known, -1))
    episodes = []
    for a, b in zip(starts, ends, strict=True):
        hits = np.flatnonzero(ok[a : b + 1])
        episodes.append(
            [
                int(a),
                int(b),
                round(float(dt[a + 1 : a + hits[0] + 1].sum()), 3)
                if len(hits)
                else None,
            ]
        )
    report["episodes"] = episodes
    return report


def score(root, split):
    folder = root / split
    y, diag = truth(root, split)
    np.save(folder / "truth.npy", y)
    z = load_replay(folder)
    m = z["m"]
    possible = (
        (m[:, :, 0] > 0)
        & (m[:, :, 1] == y[:, None, 0])
        & (np.linalg.norm(m[:, :, 2:4] - y[:, None, 1:3], axis=2) <= 0.25)
    )
    good = possible & (m[:, :, 4] == y[:, None, 3]) & (m[:, :, 9] >= 0)
    methods = {}
    preds = dict(answers(z, folder))
    for k, d in preds.items():
        a = methods[k] = measures(y, d, z["dt"], split)
        print(
            k,
            *[
                a[q]
                for q in (
                    "known",
                    "issued",
                    "address",
                    "joint",
                    "xy25",
                    "gross",
                    "off",
                    "unknown",
                    "miss",
                )
            ],
        )
    for i, site in enumerate(KNOWN):
        if site not in diag:
            continue
        mask = (y[:, 0] == i) & (y[:, 3] >= 0)
        direct = z["direct"][:, i, 0]
        success = (np.linalg.norm(y[:, 1:3] - direct[:, 2:4], axis=1) <= 0.25) & (
            direct[:, 4] > 0
        )
        prob = y[:, 5]
        table = diag[site]
        from scipy.stats import rankdata

        n = success[mask].sum()
        auc = (
            (rankdata(prob[mask])[success[mask]].sum() - n * (n + 1) / 2)
            / (n * (mask.sum() - n))
            if 0 < n < mask.sum()
            else None
        )
        table.update(
            auc=auc,
            inside=int(mask.sum()),
            rate=float(success[mask].mean()) if mask.any() else None,
            predicted=float(prob[mask].mean()) if mask.any() else None,
            brier=float(np.square(prob[mask] - success[mask]).mean())
            if mask.any()
            else None,
            oracle={
                key: int((mask & flag.any(1)).sum())
                for key, flag in {
                    "main": good & (m[:, :, 5] == 0) & (m[:, :, 6] == 0),
                    "direct": good & (m[:, :, 6] == 0),
                    "all": good,
                    "metric": possible,
                }.items()
            },
        )
        print(site, table)
    np.savez(folder / "predictions.npz", **preds)
    report = {
        "maps": diag,
        "methods": methods,
        "seconds": float(z["dt"].sum()),
        "timing_ms": np.percentile(
            np.c_[z["match"], z["ms"], np.load(folder / "hloc.npy")[:, -1]],
            [50, 95],
            axis=0,
        ).tolist(),
    }
    (folder / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    for s in sys.argv[2:]:
        score(ROOT / sys.argv[1], s)
