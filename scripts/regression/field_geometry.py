"""Два независимых фона STUDIO. Контрольная сцена только в папке оценщика."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".lab/survey_lab/joint/wheel")


def original():
    from source_mesh import gltf

    p = np.load(ROOT / "eval/input.npz")["ref"]

    def select(x):
        # Убираем только мелкие треугольники декоративных объектов в обзорной модели.
        a, b, c = x.transpose(1, 0, 2)
        return np.linalg.norm(np.cross(a - b, a - c), axis=1) > 0.006

    lo = p.min(0) - [6, 6, 2]
    hi = p.max(0) + [6, 6, 8]
    v, tri, _, uv, tex = gltf("court", lambda x: x, lo, hi, select=select)
    xyz = v.reshape(-1, 3, 3)
    # Срез следует за изменениями высоты ближайшей станции. Крыши доступны отдельно.
    from scipy.spatial import cKDTree

    _, near = cKDTree(p[:, :2]).query(xyz.mean(1)[:, :2])
    cut = xyz[:, :, 2].min(1) < p[near, 2] + 0.8
    print(len(v), len(tri), cut.sum(), tex.shape, flush=True)
    np.savez(ROOT / "eval/original.npz", v=v, uv=uv, tex=tex, cut=cut)


def surfaces():
    from wheel_map import Wheel, geometry

    f = Wheel()
    m = geometry("checked")
    P, C = m["P"], m["C"]
    # Облако поверхностей с цветом и сеткой треугольников. Все координаты локальны.
    y, x = np.mgrid[6:360:12, 6:480:12]
    rays = np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ np.linalg.inv(f.K).T
    grid = np.arange(x.size).reshape(x.shape)
    a = grid[:-1, :-1].ravel()
    triangles = np.vstack([np.c_[a, a + 40, a + 1], np.c_[a + 1, a + 40, a + 41]])
    dest = ROOT / "surfaces"
    dest.mkdir(exist_ok=True)
    for k in range(C.max() + 1):
        ids = np.flatnonzero(C == k)
        points, faces, colors, stations = [], [], [], []
        offset = 0
        for i in ids:
            for j, r in enumerate(f.rots):
                z = f.depths(i)[j, y, x].ravel()
                pos = (rays * z[:, None]) @ r + P[i]
                if j < 6:
                    rgb = f.rgb(6 * i + j)[y, x, ::-1].reshape(-1, 3)
                else:
                    rgb = np.full((x.size, 3), [124, 125, 124], "u1")
                depths = z[triangles]
                keep = (
                    (depths.min(1) > 0.22)
                    & (depths.max(1) < 6)
                    & (np.ptp(depths, axis=1) < 0.16 + 0.10 * depths.min(1))
                )
                if not keep.any():
                    continue
                q, t = np.unique(triangles[keep].ravel(), return_inverse=True)
                points.append(pos[q])
                faces.append(offset + t.reshape(-1, 3))
                colors.append(rgb[q])
                stations.append(np.full(len(q), i))
                offset += len(q)
        if not offset:
            raise ValueError(k)
        xyz = np.vstack(points)
        # Одно измерение на куб 13 см. Контрольные координаты для слияния не нужны.
        cell = np.rint((xyz - xyz.min(0)) / 0.13).astype("i8")
        _, ix, inv = np.unique(
            (cell[:, 0] * 2048 + cell[:, 1]) * 2048 + cell[:, 2],
            return_index=True,
            return_inverse=True,
        )
        tri = inv[np.vstack(faces)]
        tri = tri[(np.diff(np.sort(tri, axis=1), axis=1) > 0).all(1)]
        color = np.vstack(colors)[ix]
        np.savez(
            dest / f"{k:03}.npz",
            v=xyz[ix].astype("f"),
            color=color,
            tri=tri.astype("i4"),
            station=np.concatenate(stations)[ix],
        )
        if k < 5:
            print(k, len(ix), len(tri), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    {"original": original, "surfaces": surfaces}[sys.argv[1]]()
