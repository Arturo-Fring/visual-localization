"""Эталонные ракурсы только для проверки качества рендеринга на независимых позах."""

import numpy as np
from raster import Raster, optical
from render import camera
from room_data import ROOT, source


def run(s):
    if s == "court":
        cam = Raster()
        poses = np.load(source(s) / "eval/plan.npz")["queries"]
        indices = np.arange(0, len(poses), 2)
    else:
        cam = camera(s)
        poses = np.load(ROOT / "test" / s / "eval/poses.npy")
        indices = np.arange(6, 960, 15)
    p = ROOT / "eval/targets" / s
    p.mkdir(parents=True, exist_ok=True)
    for i in indices:
        x = poses[i]
        rgb, z = cam.capture(x[:3], optical(*x[3:]))
        np.savez(p / f"{i:05}.npz", rgb=rgb, z=z, pose=x)
    print(s, len(indices), flush=True)


if __name__ == "__main__":
    for s in ("apartment_0", "office", "court"):
        run(s)
