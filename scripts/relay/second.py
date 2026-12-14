"""Повторный закрытый сбор после анализа ошибок первого контроля."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from visual import ROOT


def plan():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    rng = np.random.default_rng(952711)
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
            dt = rng.uniform(0.09, 0.39, 80)
            t = np.cumsum(dt)
            s = np.cumsum(
                dt * (0.4 + 0.31 * np.sin(t * 0.8 + rng.uniform(-np.pi, np.pi)))
            )
            assert s[-1] < arc[-1]
            xyz = np.array([np.interp(s, arc, x) for x in pts.T]).T
            xyz[:, 2] += 0.55 + 0.04 * np.cos(t * 1.1 + j)
            # Независимое вращение камеры, в том числе при медленном движении и при ходе назад.
            angle = (
                rng.uniform(-np.pi, np.pi)
                + rng.uniform(-0.65, 0.65) * t
                + 1.1 * np.sin(t * 0.67 + j)
            )
            pitch = rng.uniform(-0.1, 0.16) + 0.14 * np.sin(t * 0.6 + j)
            records.append((group, np.c_[xyz, angle, pitch], dt))
    rng.shuffle(records)
    groups, pos, dt = zip(*records, strict=True)
    loc = ROOT / "repeat"
    loc.mkdir(exist_ok=True)
    np.save(loc / "dt.npy", np.concatenate(dt))
    np.savez(
        ROOT / "eval/repeat.npz", poses=np.vstack(pos), group=np.repeat(groups, 80)
    )
    print(len(groups), len(np.vstack(pos)))


def render():
    import cv2
    from raster import Raster, optical

    cam = Raster()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(1520)
    out = ROOT / "repeat"
    for i, p in enumerate(np.load(ROOT / "eval/repeat.npz")["poses"]):
        im, _ = cam.capture(p[:3], optical(*p[3:]), False)
        # Постоянная цветопередача внутри проезда, небольшое межкадровое изменение экспозиции.
        if i % 80 == 0:
            gamma = rng.uniform(0.8, 1.35)
            color = rng.uniform(0.8, 1.1, 3)
        table = (np.arange(256) / 255) ** gamma * 255
        lut = np.uint8(
            np.clip(table[:, None] * color * (1 + 0.07 * np.cos(0.26 * i)), 0, 255)
        ).reshape(256, 1, 3)
        result = cv2.LUT(im, lut)
        if i % 80 in range(27, 31):
            result[:] = 0
        assert cv2.imwrite(
            str(out / "next.png"), result[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        (out / "next.png").replace(out / f"{i:05}.png")
        if i % 1000 == 999:
            print(i + 1, flush=True)


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
