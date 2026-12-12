"""Проверка генератора в изоляции от сохранённых результатов Motion."""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import sim
from raster import Raster, optical


def check(render=False):
    root = sim.D
    with tempfile.TemporaryDirectory() as test:
        sim.D = Path(test)
        (sim.D / "eval").mkdir()
        try:
            _poses, q = sim.prepare()
            assert np.shape(q) == (95, 5)
            np.testing.assert_allclose(
                q[0], [1.81512901, -9.17, 0.41271249, 2.30879093, 0.15196556], atol=1e-8
            )
            for f in sim.D.rglob("*.npy"):
                np.testing.assert_array_equal(
                    np.load(f), np.load(root / f.relative_to(sim.D))
                )
        finally:
            sim.D = root
    if render:
        cam = Raster()
        for i, p in enumerate(q):
            rgb, _ = cam.capture(np.array(p[:3]), optical(*p[3:]), False)
            bgr = rgb[:, :, ::-1]
            for prefix, x in [("", bgr), ("s", sim.stress(bgr, 17000 + i))]:
                np.testing.assert_array_equal(
                    x, cv2.imread(str(root / "queries" / f"{prefix}{i:05}.png"))
                )
        print("95 RGB + 95 stress matched")


if __name__ == "__main__":
    check("--render" in sys.argv)
