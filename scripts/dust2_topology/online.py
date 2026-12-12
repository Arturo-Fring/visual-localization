"""Локализация нового RGB или одной непрерывной записи. Калибровка Atlas 480×360."""

import argparse
import json
import sys

import cv2
import numpy as np
import torch
from features import local
from locate import CameraMap

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from augment import extended_bank
from localize import AtlasPlaces


class Observer:
    def __init__(self, mode):
        self.map = AtlasPlaces()
        self.bank = CameraMap("clean", "safe")
        self.extra = extended_bank("directed") if mode == "confirmed" else None
        self.backup = None
        self.source = None
        self.mode = mode
        self.last = None
        self.age = 0

    def observe(self, rgb):
        if rgb.shape != (360, 480, 3):
            raise ValueError("Ожидается RGB 480×360 с калибровкой Atlas")
        p, d = local(rgb)
        r = self.bank.predict(p, d) if len(d) >= 10 else {"n": 0}
        source = "base"
        if self.extra:
            alt = self.extra.predict(p, d) if len(d) >= 10 else {"n": 0}
            pt = self.map.m.metric(alt["center"])[:2] if alt["n"] else None
            if (
                not r["n"]
                and pt is not None
                and self.backup is not None
                and np.linalg.norm(pt - self.backup) <= 0.40
            ):
                r = alt
                source = "directed"
            self.backup = pt
        x = self.map.m.metric(r["center"])[:2] if r["n"] else None
        self.age += 1
        if self.age > 3 or self.mode == "single":
            self.last = None
        if x is not None and self.last is not None:
            if (
                self.mode in ("speed", "confirmed")
                and np.linalg.norm(x - self.last) > 0.40 * self.age
            ):
                x = None
            if (
                self.mode == "graph"
                and self.age == 1
                and not self.map.transition[
                    self.map.place(x), self.map.place(self.last)
                ]
            ):
                x = None
        if x is not None:
            self.source = source
            self.last = x
            self.age = 0
        if self.last is None:
            return {"status": "unknown", "place": None}
        dist, j = self.map.snap.query(self.last)
        z = self.map.z
        state = int(z["states"][self.map.mask][j])
        return {
            "status": "held" if self.age else "pnp",
            "source": self.source,
            "place": int(self.map.regions[j]),
            "parent": int(z["parents"][self.map.mask][j]),
            "part": state if state >= 0 and dist <= 0.25 else None,
            "snap_m": round(float(dist), 4),
            "age": self.age,
            "inliers": int(r["n"]) if self.age == 0 else 0,
            "xy": self.last.tolist(),
        }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--mode",
        choices=["single", "hold", "speed", "graph", "confirmed"],
        default="single",
    )
    args.add_argument("images", nargs="+")
    opts = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    observer = Observer(opts.mode)
    for i, f in enumerate(opts.images):
        im = cv2.imread(f)
        if im is None:
            raise FileNotFoundError(f)
        print(
            json.dumps(
                {"frame": i, **observer.observe(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))}
            ),
            flush=True,
        )
