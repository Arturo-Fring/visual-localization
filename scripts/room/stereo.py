"""Выделение глубины по двум синхронным RGB, с независимой обратной проверкой."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from room_data import ROOT, inputs, store


def match():
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=5,
        P1=8 * 25,
        P2=32 * 25,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=8,
        speckleWindowSize=60,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def stereo(left, right, fb):
    # Добавляем слева поле поиска. Первые 128 столбцов иначе целиком выпадают.
    def run(a, b):
        aa, bb = [
            cv2.copyMakeBorder(im, 0, 0, 128, 0, cv2.BORDER_REPLICATE) for im in (a, b)
        ]
        return match().compute(aa, bb)[:, 128:].astype("f") / 16

    d = run(left, right)
    back = run(right[:, ::-1], left[:, ::-1])[:, ::-1]
    v, u = np.indices(d.shape)
    x = np.rint(u - d).astype(int)
    ok = (d > 0) & (x >= 0) & (abs(back[v, x.clip(0, d.shape[1] - 1)] - d) <= 1)
    return np.divide(fb, d, out=np.zeros_like(d), where=ok)


def process(site):
    p = inputs("sgbm", site)
    pair = ROOT / "pairs" / site
    rig = np.load(pair / "rig.npz")
    fb = rig["baseline"] * rig["K"][0, 0]

    def frame(f):
        path = p / "depth" / f.with_suffix(".npy").name
        if path.exists():
            return False
        a, b = [cv2.imread(str(path), 0) for path in (f, pair / f.name)]
        assert a.shape == b.shape == (360, 480)
        store(path, stereo(a, b, fb))
        return True

    t = time.monotonic()
    files = sorted((p / "rgb").glob("?????.png"))
    with ThreadPoolExecutor(4) as pool:
        n = 0
        for i, v in enumerate(pool.map(frame, files)):
            n += int(v)
            if i % 500 == 0:
                print(site, i, round(time.monotonic() - t, 2), flush=True)
    print(site, n, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for site in sys.argv[1:]:
        process(site)
