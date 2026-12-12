"""Дополнительные проходы на исходной проверенной сети."""

import json
import sys

import cv2
import numpy as np
from raster import OUT, Raster, optical
from sample import distances, sha, stress, write


def paths(m, extra=False):
    xyz = np.array(m["xyz"])
    a = [{} for _ in xyz]
    for u, v in m["edges"]:
        a[u][v] = a[v][u] = np.linalg.norm(xyz[u] - xyz[v])
    stations = m["stations"]
    for route, (src, dst) in enumerate(
        [(1, 6), (5, 7), (3, 2)] if extra else [(7, 1), (2, 4), (4, 7)]
    ):
        u, v = stations[src], stations[dst]
        d = distances(a, v)
        path = [u]
        while path[-1] != v:
            b = path[-1]
            path.append(min(a[b], key=lambda t: a[b][t] + d[t]))
            assert d[path[-1]] < d[b]
        print(route, len(path), round(d[u], 2))
        yaw0 = np.arctan2(*(xyz[v, :2] - xyz[u, :2])[::-1]) + route * np.pi / 2
        for step, s in enumerate(
            np.arange(0.061 if extra else 0.073, d[u], 0.19 if extra else 0.17)
        ):
            ground = np.array(
                [np.interp(s, d[u] - d[path], col) for col in xyz[path].T]
            )
            sep = np.linalg.norm(xyz[stations, :2] - ground[:2], axis=1).min()
            ix = np.argmin(np.linalg.norm(xyz[:, :2] - ground[:2], axis=1))
            yield {
                "center": (ground + [0, 0, 0.57]).tolist(),
                "node": m["labels"][ix],
                "route": route,
                "step": step,
                "s": s,
                "sep": sep,
                "pitch": 3 + 3 * np.cos(s * 0.94),
                "yaw": np.rad2deg(
                    yaw0 - 0.9 + 0.8 * np.sin(0.29 * s) + 0.33 * np.cos(0.87 * s)
                )
                if extra
                else np.rad2deg(
                    yaw0 + 0.65 * np.sin(0.39 * s) + 0.22 * np.sin(0.7 * s)
                ),
            }


if __name__ == "__main__":
    m = json.loads((OUT / "map.json").read_text())
    extra = "extra" in sys.argv
    name = "extra" if extra else "drive"
    poses = list(paths(m, extra))
    write(OUT / f"{name}_truth.json", poses)
    out = OUT / name
    out.mkdir(exist_ok=True)
    cam = Raster()
    hashes = []
    for i, p in enumerate(poses):
        path = out / f"{i:04}.png"
        rgb, _ = cam.capture(
            np.array(p["center"]), optical(*np.deg2rad([p["yaw"], p["pitch"]])), False
        )
        assert cv2.imwrite(
            str(path), stress(rgb[:, :, ::-1], (9000 if extra else 5000) + i)
        )
        hashes.append([path.name, sha(path)])
    write(OUT / f"{name}_hashes.json", hashes)
    print(len(poses))
