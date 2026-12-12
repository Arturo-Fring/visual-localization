"""Пассивная локализация по кадрам одной записи с дополнительной картой."""

import argparse
import json
import sys

import cv2
import numpy as np
import torch
from features import local
from field_data import DIVISORS, FINAL, METHODS, REPEAT, D, P
from locate import CameraMap
from rescue import install

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from causal import MODES, Causal
from localize import AtlasPlaces


class Passive:
    def __init__(self, plan="rotate", mode="single", divisor=1):
        self.map = AtlasPlaces()
        path = REPEAT / D.name if FINAL else P
        groups = dict(np.load(path / "groups.npz"))
        self.parents = groups["gsvp"]
        self.bank = CameraMap("clean", "safe")
        self.reserve = None
        if plan != "base":
            with np.load(path / f"new_{plan}_{divisor}.npz") as data:
                if len(data["xyz"]) >= 10:
                    self.reserve = CameraMap("clean", "safe")
                    install(self.reserve, data)
        self.tracker = Causal(self.map, groups, mode)

    def reset(self):
        self.tracker.reset()

    def observe(self, rgb):
        if rgb.shape != (360, 480, 3):
            raise ValueError("Ожидается RGB 480×360 с калибровкой Atlas")
        p, d = local(rgb)
        r = self.bank.predict(p, d) if len(d) >= 10 else {"n": 0}
        fallback = not r["n"] and self.reserve is not None and len(d) >= 10
        extra = self.reserve.predict(p, d) if fallback else None
        xy = self.tracker.step(r, extra)
        if xy is None:
            return {"status": "unknown", "place": None}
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
            "source": self.tracker.source,
            "age": self.tracker.age,
            "xy": xy.tolist(),
            "snap_m": float(dist),
        }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--plan", choices=("base", *METHODS), default="rotate")
    args.add_argument("--mode", choices=MODES, default="single")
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
