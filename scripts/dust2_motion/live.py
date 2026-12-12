"""Локализация в собственной топологии, без карты Anchor и оценочных преобразований."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from common import D
from locate import CameraMap
from sequence import Confirm


class Places:
    def __init__(self):
        self.map = CameraMap("loops", "safe")
        cfg = json.loads((D / "topology.json").read_text())
        data = np.load(D / "loops/sparse.npz")
        self.centers = data["T"][np.searchsorted(data["ids"], cfg["seed_ids"]), :, 3]
        self.axes = np.array(cfg["basis"])[:, :2]

    def locate(self, rgb):
        if rgb.shape != (360, 480, 3) or rgb.dtype != np.uint8:
            raise ValueError("Ожидается RGB 480×360 uint8 с калибровкой K.npy")
        start = time.perf_counter()
        out = self.map.locate(rgb)
        out.pop("support", None)
        out["place"] = -1
        if out["n"]:
            out["place"] = int(
                np.argmin(
                    np.linalg.norm((self.centers - out["center"]) @ self.axes, axis=1)
                )
            )
        out["ms"] = (time.perf_counter() - start) * 1000
        return out


if __name__ == "__main__":
    cv2.setNumThreads(3)
    torch.set_num_threads(1)
    model = Places()
    gate = Confirm(model.map.unit) if sys.argv[1:2] == ["--sequence"] else None
    for f in sys.argv[2 if gate else 1 :]:
        img = cv2.imread(str(Path(f)))
        if img is None:
            raise ValueError(f)
        pose = model.locate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if gate and not gate.accept(pose):
            pose = {"n": 0, "place": -1, "ms": pose["ms"]}
        print(json.dumps(pose), flush=True)
