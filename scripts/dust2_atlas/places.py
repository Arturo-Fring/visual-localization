"""Граф по временным переходам. Кандидаты, видимость и переходы хранятся отдельно."""

import json
import sys

import numpy as np
from common import D


def build():
    import space

    core = np.load(D / "clean/sparse.npz")
    pose = dict(np.load(D / "bridge_pix/sparse.npz"))
    pose.update(view=core["ids"][core["view"]] // 8, track=core["track"])
    valid = pose["valid"]
    T = pose["T"][valid]
    origin, B, pitch = space.axes(T)
    space.D = D / "clean"
    space.topology(pose, valid, (T[:, :, 3] - origin) @ B[:, :2], pitch, B)
    path = space.D / "topology.json"
    cfg = json.loads(path.read_text())
    # Граница в ячейках Вороного не даёт разрешения ехать по прямой.
    direct = []
    inferred = []
    for a, b, steps in cfg["physical"]:
        for flag, group in ((True, direct), (False, inferred)):
            pairs = [
                pair
                for pair in steps
                if bool(pose["anchor"][np.array(pair) // 8].all()) == flag
            ]
            if pairs:
                group.append([a, b, pairs])
    cfg.update(physical=direct, inferred=inferred)
    ids = np.array(cfg["seed_ids"])
    cfg["centers"] = pose["T"][ids // 8, :, 3].tolist()
    path.write_text(json.dumps(cfg, indent=1) + "\n")


def locate(files):
    import cv2
    import torch
    from live import CameraMap, Places

    class Atlas(Places):
        def __init__(self):
            self.map = CameraMap("clean", "safe")
            cfg = json.loads((D / "clean/topology.json").read_text())
            self.centers = np.array(cfg["centers"])
            self.axes = np.array(cfg["basis"])[:, :2]

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    predictor = Atlas()
    for f in files:
        img = cv2.imread(f)
        print(
            json.dumps(predictor.locate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "rgb":
        locate(sys.argv[2:])
    else:
        raise ValueError(sys.argv[1])
