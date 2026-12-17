"""Парные проверки геометрии, вероятностной модели и причин разрыва."""

import itertools
import json
import sys
import time
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
from build import register
from evaluate import align
from infer import Policy
from measure import actual, error, quant, values
from rigid import adj, direct, evidence, image, summary
from sensors import B, Sensor, bank, folder, write
from spectral import spectral


def path_test(out, t):
    g = nx.Graph()
    for e in json.loads((out / "links.json").read_text()):
        g.add_edge(
            e["i"], e["j"], cost=0.01 + e["residual"] + 1 / max(e["inliers"], 1), **e
        )

    def propagate(path):
        T = np.eye(4)
        C = np.zeros((6, 6))
        for i, j in itertools.pairwise(path):
            h = g[i][j]
            D = np.array(h["T"])
            S = np.array(h["cov"])
            if i > j:
                D = np.linalg.inv(D)
                A = adj(D)
                S = A @ S @ A.T
            A = adj(T)
            C += A @ S @ A.T
            T = T @ D
        # Оценка неопределённости в центре конечной камеры.
        A = adj(np.linalg.inv(T))
        C = A @ C @ A.T
        return float(np.trace(C)), T

    stats = defaultdict(list)
    count = 0
    changed = 0
    tic = time.perf_counter()
    for i in sorted(g)[:: max(1, len(g) // 100)]:
        choices = nx.single_source_dijkstra_path(g, i, cutoff=0.45, weight="cost")
        for j, path in sorted(choices.items(), key=lambda x: -len(x[1]))[:3]:
            if len(path) < 3:
                continue
            local = g.subgraph(
                nx.single_source_shortest_path_length(g, i, cutoff=len(path))
            )
            opts = list(
                itertools.islice(
                    nx.shortest_simple_paths(local, i, j, weight="cost"), 4
                )
            )
            if len(opts) < 2:
                continue
            prop = [propagate(x) for x in [path] + opts]
            idx = np.argmin([r[0] for r in prop])
            count += 1
            changed += int(idx != 0)
            for tag, k in [("weight", 0), ("covariance", idx)]:
                stats[tag].append(error(np.linalg.inv(t[j]) @ t[i] @ prop[k][1]))
    return dict(
        pairs=count,
        changed=changed,
        seconds=time.perf_counter() - tic,
        **{k: values(v) for k, v in stats.items()},
    )


def quality(site):
    out = B / site
    old = folder(site)
    m = dict(np.load(out / "map.npz"))
    o = dict(np.load(old / "map.npz"))
    f = Sensor(site)
    ids = m["ids"]
    t = actual(f, ids)
    before = o.get("component", np.zeros(len(t), int))
    c = m["component"]
    common = (c == 0) & (before == 0)
    res = json.loads((out / "stats.json").read_text())
    res.update(
        stations=len(t),
        components=[int(before.max() + 1), int(c.max() + 1)],
        largest=[int(sum(before == 0)), int(sum(c == 0))],
        common=int(common.sum()),
    )

    def ate(p, ok):
        if not ok.any():
            return []
        return quant(np.linalg.norm((align(p[ok], t[ok]) - t[ok])[:, :3, 3], axis=1))

    res["ate"] = {
        name: ate(p, mask)
        for name, p, mask in [
            ("old", o["poses"], before == 0),
            ("common_old", o["poses"], common),
            ("common_new", m["raw"], common),
            ("chain", m["chain"], m["chain_component"] == 0),
        ]
        + [(tag, m[tag], c == 0) for tag in ("raw", "plain", "poses", "ba")]
    }
    oldgraph = Policy(old)
    for name, base in [("old", old), ("new", out)]:
        rows = defaultdict(list)
        for h in json.loads((base / "links.json").read_text()):
            i, j = h["i"], h["j"]
            rows["loop" if h["loop"] else "near"].append(
                error(np.linalg.inv(t[j]) @ t[i] @ h["T"])
            )
        res[name] = {k: values(v) for k, v in rows.items()}
    review = json.loads((out / "review.json").read_text())
    res["decisions"] = dict(
        Counter(("loop_" if d["loop"] else "local_") + d["reason"] for d in review)
    )
    if site == "office":
        i, j = 103, 845
        h = next(v for v in review if (v["i"], v["j"]) == (i, j))
        T = oldgraph.transform[i, j]
        edge = oldgraph.links[i][j]
        cycles = []
        for k in sorted(set(oldgraph.links[i]) & set(oldgraph.links[j])):
            cycles.append(
                [
                    k,
                    *error(
                        np.linalg.inv(T)
                        @ oldgraph.transform[i, k]
                        @ oldgraph.transform[k, j]
                    ),
                ]
            )
        res["alias"] = dict(
            **h,
            frames=ids[[i, j]],
            error=error(np.linalg.inv(t[j]) @ t[i] @ T),
            inliers=edge["inliers"],
            median=edge["residual"],
            cycles=cycles,
        )
    full = f.survey()
    truth = dict(zip(full, actual(f, full)))
    for mode, rows in [
        (
            "dense",
            [
                json.loads(v)
                for v in (B / (site + "-dense.jsonl")).read_text().splitlines()
            ],
        ),
        ("slide", json.loads((B / (site + "-slide.json")).read_text())),
    ]:
        res[mode] = values(
            [
                error(np.linalg.inv(truth[h["j"]]) @ truth[h["i"]] @ h["T"])
                for h in rows
                if h["ok"]
            ]
        )
        res[mode].update(
            pairs=len(rows),
            weak=sum(h["ok"] and h["n"] < 6 for h in rows),
            changed=sum("before" in h for h in rows),
        )
    res["paths"] = path_test(out, t)
    return res


def compare(site):
    f = Sensor(site)
    old = folder(site)
    m = dict(np.load(old / "map.npz"))
    ids = m["ids"]
    refs = bank(f, ids)
    t = actual(f, ids)
    groups = m.get("component", np.zeros(len(ids)))
    rng = np.random.default_rng(42)
    pairs = sorted(
        set(range(0, len(ids) - 1, 3 if site == "office" else 1))
        | set(np.flatnonzero(groups[1:] != groups[:-1]))
    )
    result = defaultdict(lambda: defaultdict(list))
    times = Counter()
    for i in pairs:
        j = i + 1
        a, b = [(refs[k][4], refs[k][3], refs[k][2]) for k in (i, j)]
        true = np.linalg.inv(t[i]) @ t[j]
        frames = [image(f, ids[k]) for k in (i, j)]
        visibility = evidence(true, *frames, f.K)[2] / 3468
        common = ["all", "low" if visibility < 0.35 else "visible"]
        if groups[i] != groups[j]:
            common.append("break")
        for noise in (0, 0.02):

            def perturb(X, noise=noise):
                x, d, p = X
                return x * (1 + rng.normal(0, noise, (len(x), 1))), d, p

            x, y = (perturb(a), perturb(b)) if noise else (a, b)
            for name, fn in [
                ("pnp", lambda x=x, y=y: register(x[:2], y[:2], f.K)),
                ("svd", lambda x=x, y=y: direct(x, y)),
                ("weighted", lambda x=x, y=y: direct(x, y, True)),
                ("spectral", lambda x=x, y=y: spectral(x[:2], y[:2])),
            ]:
                tic = time.perf_counter()
                r = fn()
                times[name] += time.perf_counter() - tic
                err = error(np.linalg.inv(true) @ r[0]) if r else None
                for tag in ["noise"] if noise else common:
                    result[name][tag].append(err)
                if name == "svd" and r and not noise:
                    s = summary(a, r)
                    for tag in (
                        "few" if r[1] < 22 else "many",
                        "narrow" if s["cells"] < 5 else "spread",
                        "uncertain" if s["sigma_t"] > 0.025 else "stable",
                        "line" if s["shape"] < 0.1 else "broad",
                    ):
                        result[name][tag].append(err)
    return {
        k: dict(
            ms=times[k] * 500 / len(pairs),
            **{
                tag: dict(total=len(v), **values([x for x in v if x]))
                for tag, v in rows.items()
            },
        )
        for k, rows in result.items()
    }


if __name__ == "__main__":
    for s in sys.argv[1:]:
        data = quality(s)
        write("map-" + s, data)
        write("pairs-" + s, compare(s))
        print(s, data["components"], data["ate"]["raw"], flush=True)
