"""Третий независимый поток со сменой скорости, чистым вращением и потерями обзора."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from visual import ROOT


def plan():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    rng = np.random.default_rng(1940617)
    data = json.loads(Path(".lab/dust2/global-audit-connected.json").read_text())
    m = {k: i for i, k in enumerate(data["vertices"])}
    paths = {}
    for e in data["edges"]:
        a, b = [m[v] for v in e["ends"]]
        paths[a, b] = np.array(e["xyz"])
        paths[b, a] = paths[a, b][::-1]
    bank = np.load(ROOT / "eval/world.npz")
    comp = bank["comp"]
    u, v = bank["edges"].T
    g = csr_matrix((np.ones(len(u)), (u, v)), shape=(len(comp),) * 2)
    ids = np.unique(np.load(ROOT / "eval/test.npz")["group"])
    records = []
    for group in ids:
        pool = np.where(comp == group)[0]
        for j in range(3):
            i = rng.choice(pool)
            line = []
            while len(line) < 305:
                d, pr = dijkstra(g, indices=i, return_predecessors=True)
                dest = rng.choice(pool[d[pool] > 0])
                rev = [dest]
                while rev[-1] != i:
                    rev.append(pr[rev[-1]])
                chain = rev[::-1]
                for x, y in itertools.pairwise(chain):
                    line.extend(paths[x, y][:-1])
                i = dest
            pts = np.array(line)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            dt = rng.choice([0.08, 0.12, 0.19, 0.28, 0.41], size=96)
            t = np.cumsum(dt)
            speed = rng.uniform(0.35, 0.68) * (0.8 + 0.55 * np.sin(0.65 * t + j))
            if j == 1:
                speed[25:60] = 0
            s = np.cumsum(dt * speed)
            assert s[-1] < arc[-1]
            xyz = np.array([np.interp(s, arc, x) for x in pts.T]).T
            xyz[:, 2] += 0.55 + 0.035 * np.sin(t * 0.81)
            phase = rng.uniform(-np.pi, np.pi)
            angle = phase + rng.uniform(-0.45, 0.45) * t + np.sin(0.7 * t + j)
            if j == 1:
                angle += np.cumsum(dt * (speed == 0)) * 1.05
            pitch = rng.uniform(-0.08, 0.15) + 0.15 * np.sin(t * 0.58 + j)
            records.append((group, np.c_[xyz, angle, pitch], dt, j))
    rng.shuffle(records)
    groups, pos, dt, kind = zip(*records, strict=True)
    loc = ROOT / "blind"
    loc.mkdir(exist_ok=True)
    np.save(loc / "dt.npy", np.concatenate(dt))
    np.savez(
        ROOT / "eval/blind.npz",
        poses=np.vstack(pos),
        group=np.repeat(groups, 96),
        kind=np.repeat(kind, 96),
    )
    print(len(groups), len(np.vstack(pos)))


def render():
    import cv2
    from raster import Raster, optical

    cam = Raster()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(81520)
    out = ROOT / "blind"
    data = np.load(ROOT / "eval/blind.npz")
    for i, p in enumerate(data["poses"]):
        im, _ = cam.capture(p[:3], optical(*p[3:]), False)
        j = data["kind"][i]
        t = i % 96
        if not t:
            gamma = rng.uniform(0.8, 1.3)
            color = rng.uniform(0.8, 1.15, 3)
        table = (np.arange(256) / 255) ** gamma * 255
        lut = np.uint8(
            np.clip(table[:, None] * color * (1 + 0.08 * np.cos(0.21 * i)), 0, 255)
        ).reshape(256, 1, 3)
        result = cv2.LUT(im, lut)
        if j == 2:
            result = cv2.blur(result, (1 + 2 * round(2.5 + 2 * np.sin(t * 0.19)), 1))
            if 35 <= t < 43:
                result[:] = 0
        if j == 1 and 55 <= t < 72:
            result[:, 0:180] = 32
        assert cv2.imwrite(
            str(out / "next.png"), result[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        (out / "next.png").replace(out / f"{i:05}.png")
        if i % 1000 == 999:
            print(i + 1, flush=True)


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
