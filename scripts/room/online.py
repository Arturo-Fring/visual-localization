"""Поток RGB без симулятора, измеренной глубины, исходных кадров карты и сети SALAD."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from decision import answer, features, rank
from features import local
from floorplan import load
from measure import Bank
from observations import Room, Window
from places import nearest
from room_data import ROOT, SITES, bundle


class Localizer:
    def __init__(self, mode):
        if mode not in ("stereo", "sensor"):
            raise ValueError("Нужны две проверенные карты")
        self.maps = {s: Room(mode, s, appearance=False) for s in SITES}
        self.lookup = {}
        self.banks = {}
        for s in self.maps:
            p = bundle(mode, s)
            self.banks[s] = Bank(p / "bank.npz")
            a = load(mode, s)
            g = np.load(p / "places.npz")
            if a["signature"] != g["signature"]:
                raise ValueError("Места и проходимость разных сборок")
            self.lookup[s] = nearest(a, g["labels"])
        self.model = dict(np.load(ROOT / "weights.npz"))
        self.window = Window(self.maps)
        self.history = []
        self.prev = []

    def step(self, rgb, dt):
        if rgb.shape != (360, 480, 3) or dt <= 0 or not np.isfinite(dt):
            raise ValueError("Ожидается RGB 480 × 360 и положительный интервал")
        start = time.perf_counter()
        p, d = local(rgb)
        proposals = []
        for s, m in self.maps.items():
            ix, ratio = self.banks[s].match(d)
            proposals.extend(m.propose(p, ix, ratio))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sim = np.zeros(sum(len(m.refs) for m in self.maps.values()))
        rows = self.window.extend(gray, proposals, p, np.zeros(1), sim)["h"]
        self.history = [dt] + self.history[:2]
        x = features(rows, self.prev, dt, self.history)
        self.prev = rows
        scores = rank(rows, x, self.model, "plain")
        result = answer(rows, scores)
        place = None
        if result is not None:
            code = int(self.lookup[result["site"]](result["xy"]))
            place = code if code >= 0 else None
        return {
            "pose": result,
            "place": place,
            "proposals": len(rows),
            "ms": round(1000 * (time.perf_counter() - start), 2),
        }


def run(mode, folder, limit):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    loc = Localizer(mode)
    path = Path(folder)
    files = sorted((path / "rgb").glob("?????.png"))
    dts = np.load(path / "dt.npy")
    if not files or len(files) != len(dts):
        raise ValueError("Длина dt.npy должна соответствовать RGB")
    for i, f in enumerate(files[:limit]):
        frame = cv2.imread(str(f))[:, :, ::-1].copy()
        print(
            json.dumps(
                dict(frame=i, **loc.step(frame, float(dts[i]))), allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
