"""Два ортографических разреза для оператора, привязанных к одной и той же сетке."""

import sys

import cv2
import numpy as np
from catalog import paths
from paint import call, camera, lib


def layers(p, out, original):
    if original:
        return dict(np.load(out / "original.npz"))
    p = p / "preview" if (p / "preview/surface.npz").exists() else p
    mesh = dict(np.load(p / "surface.npz"))
    mesh["uv"] = np.load(p / "uv.npz")["uv"]
    mesh["tex"] = cv2.imread(str(p / "texture.png"))[:, :, ::-1].copy()
    return mesh


def run(name):
    p, out, _, _ = paths(name)
    a = np.load(p / "auto.npz")
    size = np.array(a["reason"].shape)
    scale = 4 if max(size) < 500 else 2
    w, h = size * scale
    center = np.r_[a["origin"] + (size - 1) * 0.025, 5000.0]
    cam = camera(center, np.diag([1, -1, -1]), np.diag([5000 * scale / 0.05] * 3), w, h)
    for original in ((True,) if name in ("survey", "joint", "joint-office") else (True, False)):
        m = layers(p, out, original)
        xyz = np.ascontiguousarray(m["v"], "f")
        tri = np.ascontiguousarray(m["tri"], "i4")
        z = xyz[tri, 2]
        use = (z.min(1) < 0.82) & (z.max(1) > -1)
        tex = np.ascontiguousarray(m["tex"])
        target = np.zeros((h, w, 3), "f")
        depth = np.zeros((h, w), "f")
        call(
            lib.triangles,
            int(use.sum()),
            xyz,
            np.ascontiguousarray(m["color"]),
            tri[use],
            cam,
            np.ascontiguousarray(m["uv"][use]),
            tex,
            tex.shape[1],
            tex.shape[0],
            target,
            depth,
        )
        im = target.round().clip(0, 255).astype("u1")
        im[depth == 0] = [23, 32, 42]
        path = out / ("original.jpg" if original else "surface.jpg")
        assert cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
        print(name, path, round(float((depth > 0).mean()), 3), flush=True)
        del m


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
