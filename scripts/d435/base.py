"""Доступ к исходным массивам без изменения записей."""

import csv
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
src = Path(os.environ.get("C", Path.home() / "workbench/camera-test"))
out = Path(".lab/d435")
out.mkdir(parents=True, exist_ok=True, mode=0o700)
groups = {
    "lab1": ["survey_forward_1", "survey_reverse"],
    "lab2": ["stereo_forward", "stereo_reverse"],
    "head": ["self_head3"],
    "body": ["self_body"],
}


def load(n, i):
    return np.load(src / n / "frames" / f"{i:06}.npz", allow_pickle=False)


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            indent=2,
            default=lambda a: a.tolist(),
            allow_nan=False,
        )
    )


def csvfile(p, rows):
    if rows:
        with p.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def K(d):
    return np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1.0]])


def cal(n):
    return read(src / n / "calibration.json")


ref = cal("stereo_forward")
D = K(ref["depth_intrinsics"])
R = K(ref["rgb_intrinsics"])
E = np.array(read(src / "realsense_extrinsics.json")["T_color_depth"])
fb = D[0, 0] * ref["baseline_m"]


def transform(t, p):
    return p @ t[:3, :3].T + t[:3, 3]


def xyz(uv, z, k=D):
    return (uv - k[:2, 2]) / k.diagonal()[:2] * z[:, None]


def lift(uv, z, k=D):
    return np.column_stack((xyz(uv, z, k), z))


def project(p, k=R):
    return p[:, :2] / p[:, 2:] * k.diagonal()[:2] + k[:2, 2]


def panel(im, i):
    a = cv.resize(im, (200, 150), interpolation=cv.INTER_AREA)
    cv.rectangle(a, (0, 0), (50, 19), (0, 0, 0), -1)
    cv.putText(a, str(i), (3, 15), 0, 0.5, (255, 255, 255), 1, cv.LINE_AA)
    return a


def depthcolor(z, limit=5):
    a = cv.applyColorMap(
        np.uint8(255 * np.clip(1 - z / limit, 0, 1)), cv.COLORMAP_TURBO
    )
    a[z <= 0] = 0
    return a


def points(uv, z):
    # Пересечение цветного луча с поверхностью D4. Отбрасываем скачки на границах.
    k = np.linalg.inv(E)
    depth = np.full(len(uv), 1.0)
    for _ in range(4):
        ij = np.rint(project(transform(k, lift(uv, depth, R)), D)).astype(int)
        x, y = ij.clip([2, 2], [637, 477]).T
        d = z[y, x] * 0.001
        depth = np.maximum(d, 0.16)
    diff = np.maximum.reduce(
        [
            abs(z[y + i, x + j] * 0.001 - d)
            for i, j in [(-1, 0), (1, 0), (0, 1), (0, -1)]
        ]
    )
    good = (d > 0.16) & (d < 5) & (diff < 0.02 + 0.015 * d)
    depth = transform(E, lift(ij, d))[:, 2]
    return lift(uv, np.where(good, depth, 0), R)
