"""Relay Fresh на отдельных RGB-D опорах с произвольным положением камеры."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from inputs import Frames
from loris import Corridor
from transport import orientation

OUT = Path(".lab/regression/real")
OUT.mkdir(exist_ok=True)
R = orientation(0, 0)


def streams(site):
    if site == "corridor":
        return Corridor(), [Corridor(True, i) for i in [2, 4]]
    if site == "stairs":
        return Frames("stairs02"), [Frames("stairs01", True), Frames("stairs04", True)]
    f = Frames("chess", True)
    f.base = f.base.parent / "seq-05"
    f.files = sorted(f.base.glob("*.color.png"))
    return Frames("chess"), [Frames("chess", True), f]


def ids(f):
    return (
        list(range(len(f.files)))
        if f.site == "corridor"
        else f.queries()
        if f.query
        else f.survey()
    )


def prepare(net, f, path):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from features import local
    from pairs import padded
    from PIL import Image

    def frame(i):
        im = f.rgb(i)
        rgb = im[:, :, ::-1].copy()
        p, d = local(rgb)
        a = {}
        if not f.query:
            z = f.depth(i)
            x, y = np.rint(p).astype(int).T
            v = z[y, x]
            keep = np.flatnonzero(
                (v > 0.25)
                & (v < 15)
                & ((cv2.dilate(z, None) - cv2.erode(z, None))[y, x] < 0.08 * v)
            )[:400]
            p, d = p[keep], d[keep]
            y, x = np.mgrid[6:360:12, 6:480:12].reshape(2, -1)

            def lift(p, z):
                return (
                    (np.c_[p, np.ones(len(p))] @ np.linalg.inv(f.K).T * z[:, None]) @ R
                ).astype("f")

            a = {
                "xyz": lift(p, v[keep]),
                "probes": lift(np.c_[x, y], z[y, x])[None],
                "luma": cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[y, x][None],
            }
        return net.transform(Image.fromarray(rgb)), dict(
            p=p, d=padded(d, 648 if f.query else 400)[None], **a
        )

    items = []
    vec = []
    indices = ids(f)
    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for k in range(0, len(indices), 16):
            batch = list(pool.map(frame, indices[k : k + 16]))
            t = torch.stack([b[0] for b in batch]).to(
                next(net.model.parameters()).device
            )
            vec.append(net.model.aggregation(net.model.backbone(t)).cpu().numpy())
            items.extend(b[1] for b in batch)
    np.savez(
        path,
        vec=np.vstack(vec),
        off=np.r_[0, np.cumsum([len(a["p"]) for a in items])],
        **{key: np.concatenate([a[key] for a in items]) for key in items[0]},
    )
    print(path, len(items), flush=True)


def cache():
    from encode import model

    net = model(False, sys.argv[2])
    for site in ["stairs", "corridor", "chess"]:
        f, qs = streams(site)
        for k, v in enumerate([f, *qs]):
            path = OUT / f"{site}{k}.npz"
            if not path.exists():
                prepare(net, v, path)


if __name__ == "__main__" and sys.argv[1] == "cache":
    cache()


def graph(site, n):
    from sensors import B
    from visual import Pose

    g = [{i: Pose()} for i in range(n)]
    if site == "chess":
        return g
    a = json.loads(
        (
            B / ("corridor.json" if site == "corridor" else "181201/stairs02-bank.json")
        ).read_text()
    )
    P, C = np.array(a["P"]), np.array(a["components"])
    assert len(P) == n
    for i in range(n):
        for j in np.flatnonzero((C == C[i]) & (np.abs(np.arange(n) - i) <= 6)):
            D = np.linalg.inv(P[i]) @ P[j]
            rot = R.T @ D[:3, :3] @ R
            if rot[2, 2] < 0.94:
                continue
            t = Pose(np.arctan2(rot[1, 0], rot[0, 0]), R.T @ D[:3, 3])
            t.r = rot
            g[i][j] = t
    return g


def predict(site):
    import torch
    from online import Localizer
    from pairs import Retrieval
    from relations import Geometry
    from solve import Mapper
    from transport import Surface

    torch.set_num_threads(2)
    f, qs = streams(site)
    b = dict(np.load(OUT / f"{site}0.npz"))
    m = Mapper.__new__(Mapper)
    m.group = 1
    m.K = f.K
    m.graph = graph(site, len(b["vec"]))
    m.xyz, m.off, m.probes, m.luma = (
        b["xyz"],
        b["off"],
        b["probes"],
        b["luma"].astype("f"),
    )
    m.inside = np.linalg.norm(m.probes, axis=2) > 0.25
    loc = Localizer.__new__(Localizer)
    loc.key = "world"
    loc.mapper = m
    loc.address_graph = m.graph
    loc.geo = Geometry(m.graph)
    loc.configure(surface=Surface(m.graph, m))
    idx = Retrieval.__new__(Retrieval)
    idx.vec = torch.from_numpy(b["vec"])
    idx.desc = torch.from_numpy(b["d"])

    def pose(j, c, rot):
        T = np.eye(4)
        T[:3, :3] = R @ rot.T
        T[:3, 3] = R @ c
        return [int(j), T.tolist()]

    for k, q in enumerate(qs, 1):
        a = dict(np.load(OUT / f"{site}{k}.npz"))
        loc.reset()
        rows = []
        for l, i in enumerate(ids(q)):
            dt = (
                q.t[i] - q.t[i - 1]
                if site == "corridor" and i
                else 0.5
                if site == "corridor"
                else 5 / 30
            )
            match = idx.match(
                torch.from_numpy(a["vec"][l : l + 1]),
                torch.from_numpy(a["d"][l : l + 1]),
            )
            h = loc.observe(
                cv2.cvtColor(q.rgb(i), cv2.COLOR_BGR2GRAY),
                a["p"][a["off"][l] : a["off"][l + 1]],
                {key: v[0].numpy() for key, v in match.items()},
                dt,
            )
            hs = [
                pose(row[0], row[3:6], detail[2])
                for row, detail in loc.trace["branches"]
            ]
            rows.append(
                {
                    "best": hs[int(np.argmax([r[8] for r, _ in loc.trace["branches"]]))]
                    if hs
                    else None,
                    "hs": hs,
                    "answer": pose(h["station"], h["xyz"], loc.trace["rotation"])
                    if h
                    else None,
                }
            )
        (OUT / f"{site}{k}.json").write_text(json.dumps(rows, allow_nan=False))
        print(site, k, len(rows), flush=True)


if __name__ == "__main__" and sys.argv[1] == "predict":
    for name in sys.argv[2:]:
        predict(name)


def score():
    from evaluate import truth
    from field_score import gt
    from score import label, write

    results = {}
    for site in ["stairs", "corridor", "chess"]:
        f, qs = streams(site)
        T = gt(f)[0] if site == "corridor" else truth(f, ids(f))
        for k, q in enumerate(qs, 1):
            path = OUT / f"{site}{k}.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text())
            Q = gt(q)[0] if site == "corridor" else truth(q, ids(q))
            stats = {
                "views": len(T),
                "n": len(Q),
                "ok": 0,
                "gross": 0,
                "reject": 0,
                "available": 0,
                "best_ok": 0,
                "best_gross": 0,
                "best_reject": 0,
            }
            for x, row in zip(Q, rows, strict=True):
                inv = np.linalg.inv(x)
                stats["available"] += int(
                    any(label(inv @ T[j] @ h)[0] for j, h in row["hs"])
                )
                if row["best"]:
                    j, h = row["best"]
                    good, bad = label(inv @ T[j] @ h)
                    stats["best_ok"] += int(good)
                    stats["best_gross"] += int(bad)
                else:
                    stats["best_reject"] += 1
                if row["answer"] is None:
                    stats["reject"] += 1
                else:
                    j, h = row["answer"]
                    ok, bad = label(inv @ T[j] @ h)
                    stats["ok"] += int(ok)
                    stats["gross"] += int(bad)
            results[site + "_" + q.base.name] = stats
            print(q.base, stats)
    if len(results) == 6:
        write("real_relay", results)


if __name__ == "__main__" and sys.argv[1] == "score":
    score()
