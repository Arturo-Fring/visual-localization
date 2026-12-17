"""Опора и препятствия по восстановленной поверхности. Коды причин сохраняются отдельно."""

import hashlib
import json
import sys

import cv2
import numpy as np
from robot_profiles import CAMERA, CELL, profile
from room_data import bundle
from scipy import ndimage as nd
from scipy.spatial import cKDTree

LEGACY = profile("room")
STEP = CELL
HALF = LEGACY["side"] / 2 + LEGACY["gap"]
NAMES = ("проход", "нет опоры", "уклон", "ступень", "препятствие", "габарит")
PALETTE = np.array(
    [
        [68, 187, 154],
        [47, 58, 74],
        [236, 185, 69],
        [228, 110, 76],
        [194, 64, 88],
        [112, 99, 157],
    ],
    "u1",
)


def centers(floor, known, obstacle, rad):
    # Девять точек контакта и плоскость на всём пятне. Угол и неровность из аудита Dust II.
    k = int(np.ceil(rad / STEP))
    samples = np.stack(
        [np.roll(floor, (-i, -j), axis=(0, 1)) for i in (-k, 0, k) for j in (-k, 0, k)]
    )
    offsets = np.array(
        [[i * STEP, j * STEP, 1] for i in (-k, 0, k) for j in (-k, 0, k)]
    )
    plane = np.linalg.pinv(offsets) @ samples.reshape(9, -1)
    slope = np.linalg.norm(plane[:2], axis=0).reshape(floor.shape)
    residual = (
        np.abs(offsets @ plane - samples.reshape(9, -1)).max(0).reshape(floor.shape)
    )
    reason = np.zeros(floor.shape, "u1")
    reason[residual > LEGACY["step"]] = 3
    reason[slope > np.tan(np.deg2rad(LEGACY["slope"]))] = 2
    reason[~nd.minimum_filter(known, 2 * k + 1, mode="constant", cval=0)] = 1
    reason[nd.maximum_filter(obstacle, 2 * k + 1)] = 5
    reason[obstacle] = 4
    return reason


def compute(mode, site, *, relative=False):
    p = bundle(mode, site)
    f = np.load(p / "frame.npz")
    mesh = np.load(p / "surface.npz")
    v = mesh["v"]
    normal = mesh["normal"]
    xyz = f["xyz"]
    origin = np.floor(xyz[:, :2].min(0)) - 3
    shape = tuple(np.ceil((xyz[:, :2].max(0) + 3 - origin) / STEP).astype(int))
    cells = np.rint((v[:, :2] - origin) / STEP).astype(int)
    ok = (cells >= 0).all(1) & (cells < shape).all(1)
    if not relative:
        ok &= v[:, 2] < LEGACY["height"]
    a, b = cells[ok].T
    z = v[ok, 2]
    grid = np.indices(shape).transpose(1, 2, 0) * STEP + origin
    gap, j = cKDTree(xyz[:, :2]).query(grid)
    nominal = xyz[j, 2] - CAMERA
    # Выбираем самое близкое к ожидаемому уровню восходящее пересечение поверхности.
    dz = abs(z - nominal[a, b])
    valid = (normal[ok, 2] > 0.5) & (dz < 0.25)
    order = np.argsort(dz[valid])[::-1]
    measured = np.full(shape, np.nan, "f")
    measured[a[valid][order], b[valid][order]] = z[valid][order]
    distance, indices = nd.distance_transform_edt(
        ~np.isfinite(measured), return_indices=True
    )
    level = nd.median_filter(measured[tuple(indices)], size=3)
    known = (distance * STEP <= LEGACY["fill"]) & (gap < LEGACY["reach"])
    # Отдельная маска ненаблюдаемого пола. Не заполняем его только по траектории камеры.
    rel = z - level[a, b]
    obs = (rel > LEGACY["clearance"]) & (rel < LEGACY["height"])
    obstacle = np.zeros(shape, bool)
    obstacle[a[obs], b[obs]] = True
    reason = centers(level, known, obstacle, HALF)
    narrow = centers(level, known, obstacle, profile("room", "narrow")["side"] / 2)
    code = hashlib.sha256(
        origin.tobytes() + reason.tobytes() + level.tobytes()
    ).hexdigest()
    np.savez_compressed(
        p / ("relative.npz" if relative else "auto.npz"),
        reason=reason,
        narrow=narrow,
        origin=origin,
        step=STEP,
        known=known,
        obstacle=obstacle,
        floor=level,
        raw=measured,
        signature=code,
    )
    print(
        mode,
        site,
        shape,
        np.bincount(reason.ravel()),
        "части",
        nd.label(reason == 0)[1],
        flush=True,
    )


def override(auto, data):
    if data["version"] != 1 or data["signature"] != str(auto["signature"]):
        raise ValueError("Правка относится к другой сборке карты")
    edits = np.zeros(auto["reason"].shape, "i1")
    for item in data["polygons"]:
        value = {"pass": 1, "block": -1}[item["action"]]
        pts = np.asarray(item["cells"], float)
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or len(pts) < 3
            or not np.isfinite(pts).all()
            or (pts < 0).any()
            or (pts >= edits.shape).any()
        ):
            raise ValueError("Контур должен лежать внутри карты")
        cv2.fillPoly(edits, [np.rint(pts[:, ::-1]).astype("i4")], value)
    return edits


def load(mode, site, correction=None):
    a = dict(np.load(bundle(mode, site) / "auto.npz"))
    edits = np.zeros_like(a["reason"], dtype="i1")
    if correction:
        edits = override(a, json.loads(correction.read_text()))
    a["edits"] = edits
    a["allowed"] = ((a["reason"] == 0) | (edits == 1)) & (edits != -1)
    return a


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compute(*name.split("/"))
