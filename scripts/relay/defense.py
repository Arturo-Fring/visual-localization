"""Один проход Relay Fresh на стереокартах ROOM и планирование в профиле STUDIO."""

import gzip
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from catalog import BASE, paths
from profiles import read as profile
from propose import image_file
from visual import ROOT, read


def trace(key):
    import torch
    from online import Localizer

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _, out, _, site = paths(key)
    loc = Localizer("rooms", cached=True)
    name = "room-" + site
    points = read(name, ["p", "counts"])
    off = np.r_[0, np.cumsum(points["counts"])]
    dt = np.load(BASE / "drives" / site / "dt.npy")
    pairs = dict(np.load(ROOT / "matches" / (name + ".npz")))
    assert len(dt) == len(off) - 1 == len(pairs["view"]) == 1800
    tmp = out / "fresh.tmp"
    with gzip.open(tmp, "wt") as file:
        for i, t in enumerate(dt):
            gray = cv2.imread(str(image_file(name, i)), 0)
            h = loc.observe(
                gray,
                points["p"][off[i] : off[i + 1]],
                {k: v[i] for k, v in pairs.items()},
                t,
            )
            tr = loc.trace
            variants = []
            for (row, d), u, prob in zip(
                tr["branches"], tr["score"], tr["prob"], strict=True
            ):
                j = int(row[0])
                variants.append(
                    {
                        "j": j,
                        "site": loc.maps[loc.site[j]],
                        "p": row[3:6] + loc.mapper.centers[j],
                        "R": d[2],
                        "n": int(row[8]),
                        "age": int(row[22]),
                        "union": bool(row[2]),
                        "u": u,
                        "prob": prob,
                    }
                )
            winner = tr.get("winner")
            show = (
                winner
                if winner is not None
                else int(np.argmax(tr["score"]))
                if variants
                else None
            )
            support = None
            if h and winner is None:
                flow = tr["flow"]
                use = flow.residual < 3
                support = {
                    "xyz": flow.xyz[use] + loc.mapper.centers[h["station"]],
                    "uv": flow.dst[use],
                    "j": h["station"],
                }
            elif show is not None:
                uv, x, _, _ = tr["branches"][show][1]
                j = variants[show]["j"]
                support = {"xyz": x + loc.mapper.centers[j], "uv": uv, "j": j}
            record = {
                "h": h,
                "R": tr.get("rotation"),
                "winner": winner,
                "variants": variants,
                "support": support,
                "top": int(pairs["view"][i, 0]),
            }
            print(
                json.dumps(record, default=lambda v: v.tolist(), allow_nan=False),
                file=file,
            )
            if i % 400 == 0:
                print(key, i, flush=True)
    tmp.replace(out / "fresh.jsonl.gz")


if __name__ == "__main__" and sys.argv[1] == "trace":
    for key in sys.argv[2:]:
        trace(key)


def records(key):
    with gzip.open(paths(key)[1] / "fresh.jsonl.gz", "rt") as file:
        yield from map(json.loads, file)


class Planner:
    """Маршрут начинается в той же клетке, которая определила место."""

    def __init__(self, key):
        from regions import RasterGraph
        from scipy.spatial import cKDTree

        p, _, _, self.site = paths(key)
        _, spec, self.g = profile(key, "base")
        g = self.g
        assert np.array_equal(g["labels"], np.load(p / "places.npz")["labels"])
        self.origin = np.load(p / "auto.npz")["origin"]
        self.limit = spec["parameters"]["side"] / 2
        self.road = RasterGraph(
            g["mask"], 1 + (self.limit / np.maximum(g["margin"], 0.05)) ** 2
        )
        self.tree = cKDTree(self.origin + 0.05 * self.road.ij)
        self.labels = g["labels"][g["mask"]]
        self.goals = self.road.index[tuple(g["centers"].T)]

    def start(self, h):
        if not h or h["map"] != self.site or h["place"] is None:
            return None
        d, i = self.tree.query(h["xyz"][:2])
        assert d <= self.limit and self.labels[i] == h["place"]
        return i

    def route(self, h, goal=None):
        from scipy.sparse.csgraph import dijkstra

        start = self.start(h)
        if start is None:
            return {"status": "unknown"}
        if goal is None:
            dist = dijkstra(self.road.graph, indices=start)[self.goals]
            goal = int(np.argmax(np.where(np.isfinite(dist), dist, -1)))
        if not 0 <= goal < len(self.goals):
            raise ValueError(goal)
        end = self.goals[goal]
        if not np.isfinite(dijkstra(self.road.graph, indices=end)[start]):
            return {"status": "disconnected"}
        cells = (
            self.road.path(end, start)[::-1] if start != end else self.road.ij[[start]]
        )
        names = self.g["labels"][tuple(cells.T)]
        chain = names[np.r_[True, np.diff(names) != 0]]
        return {
            "status": "ok",
            "goal": goal,
            "meters": round(0.05 * (len(cells) - 1), 2),
            "places": chain.tolist(),
            "cells": cells.tolist(),
        }


def guide(path, goal):
    import torch
    from online import Localizer

    torch.set_num_threads(2)
    loc = Localizer("rooms", device="cpu")
    image = cv2.imread(path)
    if image is None:
        raise OSError(path)
    h = loc.step(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 0.125)
    print("Relay", h)
    if h:
        key = "office" if h["map"] == "office" else "replica"
        plan = Planner(key).route(h, goal)
        plan.pop("cells", None)
        print(plan)


if __name__ == "__main__" and sys.argv[1] == "guide":
    guide(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)


def audit(key):
    from collections import Counter

    from control import align
    from roads import control
    from scipy.sparse.csgraph import dijkstra

    p = Planner(key)
    site = p.site
    folder, spec, g = profile(key, "base")
    a = np.load(folder / "audit.npz")
    rows = list(records(key))
    gt, truth = a["gt"], a["truth"]
    assert len(rows) == len(gt) == 1800
    rot, t, _ = align("stereo", site)
    check = control(site)

    def good(ij):
        return check((p.origin + 0.05 * ij) @ rot[:2, :2] + t[:2])

    u, v = p.road.a, p.road.b
    ij = p.road.ij
    valid = good(ij)
    accepted = valid[u] & valid[v] & good((ij[u] + ij[v]) / 2)
    result = {
        "n": len(rows),
        "addressable": int((truth >= 0).sum()),
        "area": spec["stats"]["area"],
        "places": len(g["centers"]),
        "contacts": len(g["edges"]),
        "parts": spec["stats"]["parts"],
        "cells": len(valid),
        "cells_ok": int(valid.sum()),
        "links": len(u),
        "links_ok": int(accepted.sum()),
    }
    start = np.array(
        [
            p.start(row["h"]) if row["h"] and row["h"]["place"] is not None else -1
            for row in rows
        ]
    )
    goal = p.route(rows[0]["h"])["goal"]
    end = p.goals[goal]
    d, prev = dijkstra(p.road.graph, indices=end, return_predecessors=True)
    total = Counter(joint=0)
    examples = {}

    for i, row in enumerate(rows):
        h = row["h"]
        if not h:
            total["reject"] += 1
            examples.setdefault("reject", i)
            continue
        assert h["map"] == site
        error = np.linalg.norm(gt[i, :2] - h["xyz"][:2])
        total["ok"] += int(error <= 0.5)
        total["gross"] += int(error > 2)
        total["address"] += int(h["place"] == truth[i])
        total["outside"] += int(truth[i] < 0 and h["place"] is not None)
        total[h["source"]] += 1
        if error > 2:
            examples.setdefault("gross", i)
        if (
            error < 0.15
            and h["place"] != truth[i]
            and min(truth[i], h["place"] if h["place"] is not None else -1) >= 0
        ):
            examples.setdefault("boundary", i)
        if h["source"] == "transport":
            examples.setdefault("transport", i)
        if (
            any(
                o["site"] == site
                and np.linalg.norm(np.array(o["p"][:2]) - gt[i, :2]) > 2
                for o in row["variants"]
            )
            and error < 0.1
        ):
            examples.setdefault("ambiguity", i)
        j = start[i]
        if j < 0 or not np.isfinite(d[j]):
            continue
        total["planned"] += 1
        chain = [j]
        while chain[-1] != end:
            chain.append(prev[chain[-1]])
        path = ij[chain]
        ok = valid[chain].all() and good((path[1:] + path[:-1]) / 2).all()
        total["safe_samples"] += int(ok)
        if ok and h["place"] == truth[i] and error <= 0.5:
            total["joint"] += 1

    baseline = json.loads(Path("docs/lab_evidence/relay/development.json").read_text())[
        site
    ]["transport"]
    for field, old in (
        ("ok", "correct"),
        ("address", "place"),
        ("gross", "gross"),
        ("reject", "reject"),
    ):
        assert total[field] == baseline[old], (site, field, total[field], baseline[old])
    result.update(total)
    # Заранее фиксируем самый первый кадр. Не исключаем неуспешный путь.
    i = 0
    route = p.route(rows[i]["h"], goal)
    xy = np.array(route["cells"])
    assert g["mask"][tuple(xy.T)].all()
    assert (np.abs(np.diff(xy, axis=0)).sum(1) == 1).all()
    assert route["places"][0] == rows[i]["h"]["place"]
    edges = {tuple(pair) for pair in g["edges"]}
    assert all(
        tuple(sorted(pair)) in edges
        for pair in zip(route["places"][:-1], route["places"][1:], strict=True)
    )
    bad = (~good(xy)).sum() + (~good((xy[1:] + xy[:-1]) / 2)).sum()
    assert p.route(None, goal)["status"] == "unknown"
    result.update(
        control_goal=goal,
        passed=bool(bad == 0),
        bad_samples=int(bad),
        samples=2 * len(xy) - 1,
    )
    route.pop("cells")
    result.update(examples=examples, route=dict(route, frame=i))
    print(key, result, flush=True)
    return result


def test():
    """Проверка двух независимых входов RGB без журнала и контрольных поз."""
    import torch
    from online import Localizer

    expected = json.loads(Path("docs/lab_evidence/relay/defense.json").read_text())

    def forbid(event, args):
        if event == "open" and isinstance(args[0], (bytes, str)):
            path = Path(os.fsdecode(args[0])).resolve()
            if "eval" in path.parts or path.name in {
                "audit.npz",
                "original.npz",
                "fresh.jsonl.gz",
            }:
                raise AssertionError(path)

    sys.addaudithook(forbid)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    loc = Localizer("rooms", device="cpu")
    for key in ["replica", "office"]:
        loc.reset()
        planner = Planner(key)
        ref = expected[key]["route"]
        bgr = cv2.imread(str(BASE / "drives" / planner.site / "rgb" / "00000.png"))
        h = loc.step(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 0.125)
        assert h and h["map"] == planner.site and h["place"] == ref["places"][0], h
        route = planner.route(h, ref["goal"])
        assert route["status"] == "ok" and route["places"][-1] == ref["goal"]
        assert abs(route["meters"] - ref["meters"]) <= 0.15, route["meters"]
        assert planner.route(h | {"map": "other"})["status"] == "unknown"
        assert planner.route(h | {"place": None})["status"] == "unknown"
        from scipy.sparse.csgraph import connected_components

        _, part = connected_components(planner.road.graph)
        other = np.flatnonzero(part[planner.goals] != part[planner.start(h)])
        assert planner.route(h, other[0])["status"] == "disconnected"
        print(key, h["place"], route["meters"], flush=True)
    loc.reset()
    assert loc.step(np.zeros_like(bgr), 0.125) is None


if __name__ == "__main__" and sys.argv[1] == "test":
    test()


if __name__ == "__main__" and sys.argv[1] == "audit":
    dest = Path("docs/lab_evidence/relay/defense.json")
    data = {key: audit(key) for key in ["replica", "office"]}
    if "check" in sys.argv:
        assert data == json.loads(dest.read_text())
    else:
        dest.write_text(json.dumps(data, indent=2) + "\n")
