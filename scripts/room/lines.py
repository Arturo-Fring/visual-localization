"""Оценка наклона и направления стен только по отрезкам в левом кадре."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from room_data import ROOT, source


def estimate(path):
    img = cv2.imread(str(path), 0)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(img)[0]
    if lines is None:
        return np.zeros(4), np.zeros((0, 2, 2))
    a = lines.reshape(-1, 2, 2).astype(float) - K[:2, 2]
    dx, dy = np.diff(a, axis=1)[:, 0].T
    length = np.hypot(dx, dy)
    # Прямая через вертикальные рёбра пересекает ось X=0 в общей точке схода.
    cross = a[:, 0, 0] * dy - a[:, 0, 1] * dx
    p = np.arctan(K[0, 0] * dx / np.where(abs(cross) > 1e-8, cross, 1e-8))
    # Оптическая вертикаль имеет направление [0,-cos(p),-sin(p)].
    # u*dy - v*dx + f*c*dx/s = 0.
    p = -p
    vertical = (abs(dx) < 0.3 * abs(dy)) & (abs(p) < np.pi / 6)
    weight = length**2 * vertical * abs(cross) / (length + 1e-8)
    hist = np.histogram(p, bins=120, range=(-np.pi / 6, np.pi / 6), weights=weight)[0]
    smooth = np.convolve(hist, [1, 2, 3, 2, 1], "same")
    pitch = np.deg2rad((smooth.argmax() + 0.5) * 0.5 - 30)
    keep = abs(p - pitch) < np.deg2rad(1.5)
    w = weight * keep
    return np.array([w @ p, w.sum(), length.sum(), len(lines)]), a


def heading(a, pitch):
    dx, dy = np.diff(a, axis=1)[:, 0].T
    f = K[0, 0]
    l = np.hypot(dx, dy)
    # Нормаль к плоскости через отрезок и оптический центр, пересечение с горизонтом.
    c, s = np.cos(pitch), np.sin(pitch)
    x, y = a[:, 0].T
    q = c * (x * dy - y * dx) - s * f * dx
    # Компоненты нормали в горизонтальной плоскости (вперёд, влево).
    u = q + 1j * f * dy
    t = np.abs(u)
    ok = (t > f * l * 0.12) & (l > 10)
    if not ok.any():
        return 0j
    z = u[ok] / t[ok]
    weights = l[ok] * t[ok]
    return np.sum(weights * z**4)


def run(site):
    global K
    cv2.setNumThreads(1)
    src = source(site)
    K = np.load(src / "K.npy")
    files = sorted((src / "rgb").glob("?????.png"))
    begin = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(estimate, files))
    raw = np.array([r[0] for r in rows])
    from scipy.ndimage import gaussian_filter1d

    support = gaussian_filter1d(raw[:, 1], 1.0)
    tilt = gaussian_filter1d(raw[:, 0], 1.0) / np.maximum(support, 1e-8)
    walls = np.array([heading(r[1], p) for r, p in zip(rows, tilt, strict=True)])
    np.savez(ROOT / (site + "_lines.npz"), raw=raw, pitch=tilt, walls=walls)
    print(
        site,
        len(files),
        np.rad2deg(np.percentile(tilt, [5, 50, 95])),
        time.monotonic() - begin,
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
