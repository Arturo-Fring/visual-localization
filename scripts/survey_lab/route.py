"""Plan from a predicted camera on a Studio profile. No snapping through walls."""

import json
import sys

import numpy as np
from infer import infer
from navigation import CELL, DIR, KEY, paths, read
from regions import RasterGraph
from scipy import ndimage as nd


class Planner:
    def __init__(self, name="base", blocked=None, key=KEY):
        p = paths(key)[0]
        self.origin = np.load(p / "auto.npz")["origin"]
        f = np.load(p / "frame.npz")
        self.poses = np.tile(np.eye(4), (len(f["xyz"]), 1, 1))
        self.poses[:, :3, 3] = f["xyz"]
        self.poses[:, :3, :3] = f["rot"]
        _, cfg, self.g = read(key, name)
        mask = self.g["mask"].copy()
        self.pad = int(cfg["stats"]["radius"] / CELL + 0.5)
        if blocked is not None:
            mask &= ~nd.maximum_filter(blocked, size=self.pad * 2 + 1)
        self.cc = nd.label(mask)[0]
        self.roads = RasterGraph(
            mask,
            1
            + (
                self.pad
                * CELL
                / np.maximum(CELL, nd.distance_transform_edt(mask) * CELL)
            )
            ** 2,
        )

    def xy(self, decision):
        return (self.poses[decision["j"]] @ decision["T"])[:2, 3]

    def cell(self, xy):
        ij = np.rint((xy - self.origin) / CELL).astype(int)
        return tuple(ij) if (ij >= 0).all() and (ij < self.cc.shape).all() else None

    def plan(self, decision, goal):
        if not decision:
            return "no localization", []
        i = self.cell(self.xy(decision))
        if i is None or not self.cc[i]:
            return "outside support", []
        if goal < 0 or goal >= len(self.g["centers"]):
            return "unknown goal", []
        j = tuple(self.g["centers"][goal])
        if self.cc[i] != self.cc[j]:
            return "disconnected", []
        ij = self.roads.path(self.roads.index[i], self.roads.index[j])
        return "ok", ij.tolist()


if __name__ == "__main__":
    name = sys.argv[1]
    planner = Planner(name)
    rows = infer(DIR / "base.json")["rows"]
    decision = rows[int(sys.argv[2])]["decisions"].get("stream")
    status, ij = planner.plan(decision, int(sys.argv[3]))
    path = paths(KEY)[1] / "profiles" / name / "request.json"
    path.write_text(
        json.dumps(
            {
                "frame": int(sys.argv[2]),
                "goal": int(sys.argv[3]),
                "status": status,
                "ij": ij,
            }
        )
    )
    print(status, round(max(0, len(ij) - 1) * CELL, 2), "m", path)
