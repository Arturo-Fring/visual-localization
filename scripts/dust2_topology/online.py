"""Локализация нового RGB или одной непрерывной записи. Калибровка Atlas 480×360."""

import argparse
import json
import sys

import cv2
import torch
from features import local
from locate import CameraMap

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from augment import extended_bank
from localize import AtlasPlaces
from tracker import Tracker


class Observer:
    def __init__(self, mode):
        self.map = AtlasPlaces()
        self.bank = CameraMap("clean", "safe")
        self.extra = (
            extended_bank("directed") if mode in ("confirmed", "cold") else None
        )
        self.tracker = Tracker(self.map, mode)

    def reset(self):
        """Забыть предыдущую запись, не загружая карту на GPU повторно."""
        self.tracker.reset()

    def observe(self, rgb):
        if rgb.shape != (360, 480, 3):
            raise ValueError("Ожидается RGB 480×360 с калибровкой Atlas")
        p, d = local(rgb)
        r = self.bank.predict(p, d) if len(d) >= 10 else {"n": 0}
        extra = (
            self.extra.predict(p, d)
            if self.extra is not None and len(d) >= 10
            else None
        )
        xy = self.tracker.step(r, extra)
        if xy is None:
            return {"status": "unknown", "place": None}
        dist, j = self.map.snap.query(xy)
        state = int(self.map.states[j])
        return {
            "status": "held" if self.tracker.age else "pnp",
            "source": self.tracker.source,
            "place": int(self.map.regions[j]),
            "parent": int(self.map.parents[j]),
            "part": state if state >= 0 and dist <= 0.25 else None,
            # Это порог в системе самой карты. Масштаб из контрольной сцены здесь недоступен.
            "within_map": bool(dist <= 0.25),
            "snap_m": round(float(dist), 4),
            "age": self.tracker.age,
            "inliers": self.tracker.inliers,
            "xy": xy.tolist(),
        }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--mode",
        choices=["single", "hold", "speed", "graph", "confirmed", "cold"],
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
