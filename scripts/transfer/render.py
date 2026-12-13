"""Сенсорный поток. Глубина публикуется только для обследования."""

import sys
from pathlib import Path

import cv2
import numpy as np
from raster import Raster, optical

ROOT = Path(".lab/transfer")


def camera(site):
    if site == "office":
        return Raster(source=ROOT / site / "cs_office.gltf")
    from apartment import Apartment

    return Apartment(ROOT / site)


def survey(site):
    out = ROOT / "atlas" / site
    cam = camera(site)
    poses = np.load(out / "eval/survey.npy")
    for folder in ("rgb", "depth"):
        (out / folder).mkdir(exist_ok=True)
    for i, p in enumerate(poses):
        file = out / "rgb" / f"{i:05}.png"
        zfile = out / "depth" / f"{i:05}.npy"
        if file.exists() and zfile.exists():
            continue
        rgb, z = cam.capture(p[:3], optical(*p[3:]))
        if not cv2.imwrite(
            str(file), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(file)
        np.save(zfile, np.rint(z.clip(0, 60) * 1000).astype("u2"))
        if i % 200 == 0:
            print(site, i, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    survey(sys.argv[1])
