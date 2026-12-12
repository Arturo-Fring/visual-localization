"""Пассивная локализация по кадрам одной записи с дополнительной картой."""

import argparse
import json
import sys

import cv2
import numpy as np
import torch
from features import local
from field_data import DIVISORS, METHODS, P
from locate import CameraMap
from rescue import install

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from localize import AtlasPlaces
from tracker import Tracker


class Passive:
    def __init__(self, plan="rotate", mode="graph", divisor=1):
        self.map = AtlasPlaces()
        self.parents = np.load(P / "groups.npz")["gsvp"]
        self.bank = CameraMap("clean", "safe")
        self.reserve = None
        if plan != "base":
            with np.load(P / f"new_{plan}_{divisor}.npz") as data:
                if len(data["xyz"]) >= 10:
                    self.reserve = CameraMap("clean", "safe")
                    install(self.reserve, data)
        self.tracker = Tracker(self.map, mode)
        self.source = None

    def reset(self):
        self.source = None
        self.tracker.reset()

    def observe(self, rgb):
        if rgb.shape != (360, 480, 3):
            raise ValueError("Ожидается RGB 480×360 с калибровкой Atlas")
        p, d = local(rgb)
        r = self.bank.predict(p, d) if len(d) >= 10 else {"n": 0}
        fallback = not r["n"] and self.reserve is not None and len(d) >= 10
        if fallback:
            r = self.reserve.predict(p, d)
        xy = self.tracker.step(r)
        if xy is None:
            return {"status": "unknown", "place": None}
        if not self.tracker.age:
            self.source = "reserve" if fallback else "base"
        dist, j = self.map.snap.query(xy)
        # За пределами носителя выдаём координату для диагностики, но не навязываем адрес.
        place = int(self.map.regions[j]) if dist <= 0.25 else None
        return {
            "status": "outside"
            if place is None
            else "held"
            if self.tracker.age
            else "pnp",
            "place": place,
            "group": None if place is None else int(self.parents[place]),
            "source": self.source,
            "age": self.tracker.age,
            "xy": xy.tolist(),
            "snap_m": float(dist),
        }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--plan", choices=("base", *METHODS), default="rotate")
    args.add_argument(
        "--mode", choices=("single", "speed", "graph", "cold"), default="graph"
    )
    args.add_argument("--divisor", type=int, choices=DIVISORS, default=1)
    args.add_argument("images", nargs="+")
    opts = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    observer = Passive(opts.plan, opts.mode, opts.divisor)
    for path in opts.images:
        im = cv2.imread(path)
        if im is None:
            raise FileNotFoundError(path)
        print(
            json.dumps(observer.observe(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))),
            flush=True,
        )
