"""Восстановленные камеры и граф общих треков ROOM как частный случай локальных карт."""

import sys

import cv2
import numpy as np
import track
from relations import build
from solve import Mapper
from visual import ROOT, Pose


class RoomMapper(Mapper):
    group = 1

    def __init__(self, key):
        data = dict(np.load(ROOT / f"room_{key}.npz"))
        self.xyz = data["xyz"]
        self.off = data["off"]
        self.K = data["K"]
        self.probes = data["probes"]
        self.luma = data["luma"].astype("f")
        dist = np.linalg.norm(self.probes, axis=2)
        self.inside = (dist < 16) & (dist > 0.25)
        self.centers = data["cams"]
        self.graph = [{i: Pose()} for i in range(len(self.centers))]
        for i, j in data["edges"]:
            self.graph[i][j] = Pose(t=self.centers[j] - self.centers[i])
            self.graph[j][i] = self.graph[i][j].inv()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for k in sys.argv[1:]:
        track.mapper = RoomMapper("court" if k == "court" else "rooms")
        name = "room-" + k
        track.run(name)
        build(name, track.mapper.graph)
