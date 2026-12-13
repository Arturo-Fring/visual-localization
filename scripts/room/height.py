"""Масштаб по монтажной высоте. Наклон следует из точек схода вертикалей."""

import sys

import numpy as np
from room_data import ROOT, inputs, store
from scipy.ndimage import median_filter


def run(site):
    dst = inputs("floor", site)
    src = ROOT / "mono" / "atlas" / site
    files = sorted((src / "depth").glob("?????.npy"))
    p = np.load(ROOT / (site + "_lines.npz"))["pitch"]
    k = np.load(src / "K.npy")
    y = (np.arange(260, 360, 3)[:, None] - k[1, 2]) / k[1, 1]
    heights = []
    for f, a in zip(files, p, strict=True):
        z = np.load(f)[260::3, 80:400:3] * 0.001
        heights.append(np.median(z * (y * np.cos(a) + np.sin(a))))
    heights = np.array(heights)
    h = np.concatenate([median_filter(v, 5) for v in np.array_split(heights, 2)])
    h = np.where(h > 0.1, h, np.median(h))
    print(site, np.percentile(h, [5, 50, 95]), flush=True)
    for f, v in zip(files, h, strict=True):
        store(dst / "depth" / f.name, np.load(f) * 0.00055 / v)
    d = dict(np.load(src / "metric/backproject.npz"))
    d["xyz"] *= np.repeat(0.55 / h, np.diff(d["offset"]))[:, None]
    d["pitch"] = p
    (dst / "metric").mkdir(exist_ok=True)
    np.savez(dst / "metric/backproject.npz", **d)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
