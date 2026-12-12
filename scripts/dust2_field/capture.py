"""Симулятор записи. Выводит исключительно RGB в каталог наблюдений."""

import sys

import cv2
import numpy as np
from field_data import ROOT, ROUND, SITES
from raster import Raster, optical
from sample import stress


def capture(cam, site, tag):
    folder = ROOT / site / tag
    folder.mkdir(exist_ok=True)
    data = np.load(folder.parent / "eval" / f"{tag}.npz")
    for i, p in enumerate(data["poses"]):
        im = cam.capture(p[:3], optical(*p[3:]), False)[0][:, :, ::-1]
        if data["stress"][i]:
            im = stress(
                im, 713000 + (ROUND - 1) * 100000 + SITES.index(site) * 10000 + i
            )
        if not cv2.imwrite(str(folder / f"{i:05}.png"), im):
            raise OSError(folder)
    print(site, tag, i + 1, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    camera = Raster()
    for site in sys.argv[2:]:
        capture(camera, site, sys.argv[1])
