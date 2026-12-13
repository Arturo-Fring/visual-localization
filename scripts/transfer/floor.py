"""Только стенд генератора. Проверяем сечение препятствий и опору пола по видимой сетке."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".lab/transfer")
STEP = 0.05


def rasterize(tris, origin, z, shape):
    floor = np.zeros(shape, "u1")
    occupied = floor.copy()
    for chunk in tris:
        low = chunk[:, :, 2].min(1) - z
        high = chunk[:, :, 2].max(1) - z
        ij = np.rint((chunk[:, :, :2] - origin) / STEP).astype("i4")[:, :, ::-1].copy()
        for sel, img in (
            ((low >= -0.045) & (high <= 0.045), floor),
            ((low < 0.75) & (high > 0.05), occupied),
        ):
            for a in ij[sel]:
                cv2.fillConvexPoly(img, a, 1)
    return floor, occupied


def save(site, tris, origin, shape, z):
    floor, occ = rasterize(tris, np.array(origin), z, shape)
    free = floor * (1 - occ)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * STEP
    np.savez(
        ROOT / site / "nav.npz",
        floor=floor,
        occ=occ,
        d=dist,
        origin=origin,
        z=z,
        step=STEP,
    )
    pix = np.stack([free * 120, free * 120, occ * 110], axis=2)
    pix[dist >= 0.45] = [245, 210, 61]
    cv2.imwrite(
        str(ROOT / site / "floor.png"),
        cv2.resize(
            pix.transpose(1, 0, 2)[::-1],
            (840, int(840 * shape[1] / shape[0])),
            interpolation=cv2.INTER_AREA,
        ),
    )
    for safe in (0.45, 0.33):
        _n, _lab, stat, _ = cv2.connectedComponentsWithStats(
            (dist >= safe).astype("u1"), connectivity=4
        )
        print(safe, stat[1:][np.argsort(-stat[1:, -1])[:6]])


if __name__ == "__main__":
    site = sys.argv[1]
    if site == "office":
        from raster import geometry, load_export

        doc, bins, _ = load_export(ROOT / "office/cs_office.gltf")
        save(
            site,
            (a[:, :3].reshape(-1, 3, 3) for a in geometry(doc, bins)),
            [-55, -62],
            (1720, 2080),
            -4.064,
        )
    else:
        raw = np.load(ROOT / site / "mesh.npz")
        save(
            site,
            (
                raw["v"][q][:, [a, b, c]]
                for q in np.array_split(raw["q"], 100)
                for a, b, c in ((0, 1, 2), (0, 2, 3))
            ),
            raw["origin"],
            tuple(raw["shape"]),
            raw["z"],
        )
