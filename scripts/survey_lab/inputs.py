"""Sensor adapters. This module has no dependency on evaluation poses."""

from pathlib import Path

import cv2
import numpy as np
from room_data import source

ROOT = Path(".lab/survey_lab")
cv2.setNumThreads(1)


def closest(t, values):
    return int(np.argmin(np.abs(values - t)))


DEPTHS = ("mono", "ffs", "sgbm")


class Frames:
    def __init__(self, site, query=False, stream=None):
        self.stream = stream
        if stream and (
            not query or site != "office" or stream not in ("new", "door", "chair")
        ):
            raise ValueError(stream)
        self.site = site
        self.query = query
        self.tum = site[0].isdigit()
        if self.tum:
            self.base = ROOT / "tum" / ("rgbd_dataset_freiburg" + site)
            rgb = np.loadtxt(self.base / "rgb.txt", dtype=str)
            self.times = rgb[:, 0].astype(float)
            self.files = [self.base / name for name in rgb[:, 1]]
            if not query:
                depth = np.loadtxt(self.base / "depth.txt", dtype=str)
                times = depth[:, 0].astype(float)
                self.depths = [
                    self.base / depth[closest(t, times), 1] for t in self.times
                ]
            self.K = (
                np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
                if site.startswith("1")
                else np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1.0]])
            )
            self.K[:2] *= 0.75
        elif site == "chess" or site.startswith("stairs"):
            self.base = ROOT / "chess" / ("seq-03" if query else "seq-01")
            if site.startswith("stairs"):
                self.base = ROOT / "stairs" / ("seq-" + site[-2:])
            self.files = sorted(self.base.glob("*.color.png"))
            self.K = np.array([[525.0, 0, 320], [0, 525.0, 240], [0, 0, 1.0]])
            self.K[:2] *= 0.75
        else:
            self.base = Path(".lab/room/test") / site if query else source(site)
            if stream:
                self.base = ROOT / "drives" / site / stream
            self.files = sorted((self.base / "rgb").glob("*.png"))
            self.K = np.load(
                source("apartment_0" if site == "apartment_1" else site) / "K.npy"
            )
        assert self.files, self.base

    def rgb(self, i):
        return cv2.resize(
            cv2.imread(str(self.files[i])), (480, 360), interpolation=cv2.INTER_AREA
        )

    def depth(self, i):
        if self.query:
            raise PermissionError("RGB-only query")
        if getattr(self, "alternative", None) in DEPTHS:
            path = (
                Path(".lab/room")
                / self.alternative
                / "atlas"
                / self.site
                / "depth"
                / f"{i:05}.npy"
            )
            return np.load(path).astype("f") * 0.001
        if not self.tum and self.site != "chess" and not self.site.startswith("stairs"):
            return np.load(self.base / "depth" / f"{i:05}.npy").astype("f") * 0.001
        file = self.depths[i] if self.tum else self.base / f"frame-{i:06}.depth.png"
        z = cv2.imread(str(file), -1)
        z[z == 65535] = 0
        return cv2.resize(z, (480, 360), interpolation=cv2.INTER_NEAREST).astype(
            "f"
        ) / (5000 if self.tum else 1000)

    def survey(self, partial=False):
        n = len(self.files)
        if self.tum:
            stop = int(n * 0.55)
        elif self.site == "chess" or self.site.startswith("stairs"):
            stop = n
        else:
            stop = n // 2
        if partial:
            stop = stop // 2
        return list(
            range(
                0,
                stop,
                3
                if self.tum or (self.site == "chess" or self.site.startswith("stairs"))
                else 1,
            )
        )

    def queries(self):
        if self.stream:
            return list(range(len(self.files)))
        n = len(self.files)
        if self.tum:
            return list(range(int(0.65 * n), n, 3))
        if self.site == "chess" or self.site.startswith("stairs"):
            return list(range(0, n, 5))
        return list(range(0, n, 4))
