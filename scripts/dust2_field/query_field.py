"""Прогноз до съёмки для заданной позиции в локальной системе Atlas."""

import argparse
import json

import numpy as np
from field_data import BASE, EXTENDED, D, H, Map
from scipy.spatial import cKDTree


class Field:
    def __init__(self, extended=False):
        root = (EXTENDED if extended else BASE) / D.name
        f = np.load(root / "features.npz")
        self.xy = f["centers"][:, :2]
        self.tree = cKDTree(self.xy)
        self.angles = f["angles"]
        self.p = np.load(root / ("forecast3.npz" if extended else "forecast2.npz"))[
            "full_trees"
        ]
        self.m = Map()
        self.regions = np.load(H / "regions.npz")["labels"]

    def query(self, x, y, yaw_deg):
        # За пределами половины диагонали сетки не копируем прогноз на произвольное расстояние.
        xy = np.array([x, y])
        cell = self.m.cell(xy)
        place = -1
        if ((cell >= 0) & (cell < self.m.shape)).all():
            place = int(self.regions[tuple(cell)])
        distance, i = self.tree.query(xy)
        out = {
            "place": place if place >= 0 else None,
            "distance_m": float(distance),
            "p25": None,
        }
        if distance > 0.5 / np.sqrt(2) + 1e-8:
            return out
        j = int(np.rint(yaw_deg / 360 * len(self.angles))) % len(self.angles)
        v = self.p[i]
        out.update(
            p25=float(v[j]),
            yaw_deg=float(np.degrees(self.angles[j])),
            best_yaw_deg=float(np.degrees(self.angles[v.argmax()])),
            best_p25=float(v.max()),
            mean_p25=float(v.mean()),
        )
        return out


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("x", type=float)
    args.add_argument("y", type=float)
    args.add_argument("yaw", type=float)
    args.add_argument("--extended", action="store_true")
    a = args.parse_args()
    print(json.dumps(Field(a.extended).query(a.x, a.y, a.yaw)))
