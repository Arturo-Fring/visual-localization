"""Новый независимый проезд. Только симулятор видит исходную сцену."""

import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(".lab/survey_lab/joint")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 171227
if seed != 171227:
    root = root / str(seed)
if sys.argv[1] == "plan":
    from drive import plan

    plan("office", seed, root)
else:
    from raster import optical
    from render import camera

    cam = camera("office")
    folder = root / "drives/office"
    (folder / "rgb").mkdir(exist_ok=True)
    for i, p in enumerate(np.load(folder / "eval/poses.npy")[::4]):
        file = folder / "rgb" / f"{i:05}.png"
        if not file.exists():
            rgb, _ = cam.capture(p[:3], optical(*p[3:]))
            assert cv2.imwrite(
                str(file), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
            )
