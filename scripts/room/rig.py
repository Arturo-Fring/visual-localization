"""Только стенд обследования. Для стерео сохраняется исключительно второе цветное изображение."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from raster import optical
from render import camera
from workspace import ROOT


def capture(site):
    cv2.setNumThreads(1)
    src = ROOT / "atlas" / site
    dst = Path(".lab/room/pairs") / site
    dst.mkdir(parents=True, exist_ok=True)
    poses = np.load(src / "eval/survey.npy")
    k = np.load(src / "K.npy")
    baseline = 0.20
    np.savez(dst / "rig.npz", K=k, baseline=baseline)
    cam = camera(site)
    start = time.monotonic()
    for i, p in enumerate(poses):
        name = f"{i:05}.png"
        r = optical(*p[3:])
        if i % 500 == 0:
            left, _ = cam.capture(p[:3], r, False)
            np.testing.assert_array_equal(
                left, cv2.imread(str(src / "rgb" / name))[:, :, ::-1]
            )
            print(site, i, round(time.monotonic() - start, 1), flush=True)
        if (dst / name).exists():
            continue
        right, _ = cam.capture(p[:3] + r[0] * baseline, r, False)
        if not cv2.imwrite(
            str(dst / "new.png"), right[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(name)
        (dst / "new.png").replace(dst / name)
    print(site, len(poses), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    capture(sys.argv[1])
