"""Назначение текстуры по глубине и сравнимые проекции трёх представлений."""

import ctypes as ct
import sys
import time

import cv2
import numpy as np
from room_data import ROOT, bundle, depth, grid_k, survey

lib = ct.CDLL(str(ROOT / "paint.so"))
for name in ("assign", "triangles", "splat"):
    getattr(lib, name).restype = None


def call(fn, *args):
    def ptr(a):
        if not isinstance(a, np.ndarray):
            return a
        assert a.flags.c_contiguous
        return ct.c_void_p(a.ctypes.data)

    fn(*(ptr(a) for a in args))


def camera(c, r, k, w, h):
    return np.array([*c, *r.ravel(), k[0, 0], w, h], dtype="f")


def texture(mode, site, preview=False):
    start = time.monotonic()
    p = bundle(mode, site)
    f = dict(np.load(p / "frame.npz"))
    if preview:
        p = p / "preview"
    mesh = dict(np.load(p / "surface.npz"))
    v, tri, n = [mesh[k] for k in ("v", "tri", "normal")]
    best = np.zeros(len(tri), "f")
    view = np.full(len(tri), -1, "i4")
    # На каждую сцену один лист 3840 × 2880, одинаковая площадь плитки.
    count = min(320, len(f["ids"]))
    shots = np.linspace(0, len(f["ids"]) - 1, count).round().astype(int)
    cols = 20
    rows = (count + cols - 1) // cols
    atlas = np.zeros((rows * 180, cols * 240, 3), "u1")
    for j, k in enumerate(shots):
        i = f["ids"][k]
        z = depth(mode, site, i).astype("f")
        h, w = z.shape
        cam = camera(f["xyz"][k], f["rot"][k].T, grid_k(f["K"], w), w, h)
        call(lib.assign, len(tri), v, n, tri, cam, z, best, view, j)
        y, x = divmod(j, cols)
        rgb = cv2.imread(str(survey(mode, site) / "rgb" / f"{i:05}.png"))
        atlas[y * 180 : (y + 1) * 180, x * 240 : (x + 1) * 240] = cv2.resize(
            rgb, (240, 180), interpolation=cv2.INTER_AREA
        )
    uv = np.full((len(tri), 3, 2), -1.0, "f")
    for start_id in range(0, len(view), 50000):
        ix = np.arange(start_id, min(len(view), start_id + 50000))
        ix = ix[view[ix] >= 0]
        j = view[ix]
        k = shots[j]
        local = (v[tri[ix]] - f["xyz"][k, None, :]) @ f["rot"][k]
        q = local @ f["K"].T
        grid = (q[:, :, :2] / q[:, :, 2:].clip(0.01) + 0.5) / [480, 360]
        # При переходе через шов остаёмся внутри плитки с запасом на билинейную выборку.
        grid = grid.clip([1 / 240, 1 / 180], [239 / 240, 179 / 180])
        uv[ix] = (grid + np.c_[j % cols, j // cols][:, None, :]) / [cols, rows]
    np.savez(p / "uv.npz", uv=uv, view=view, shots=shots)
    assert cv2.imwrite(str(p / "texture.png"), atlas)
    print(
        mode,
        site,
        round(float((view >= 0).mean()), 4),
        round(time.monotonic() - start, 2),
        flush=True,
    )


class Renderer:
    def __init__(self, mode, site):
        p = bundle(mode, site)
        self.mesh = dict(np.load(p / "surface.npz"))
        self.k = np.load(p / "frame.npz")["K"]
        self.uv = np.load(p / "uv.npz")["uv"]
        self.tex = cv2.imread(str(p / "texture.png"))[:, :, ::-1].copy()

    def render(self, c, r, kind, w=240):
        h = w * 3 // 4
        m = self.mesh
        cam = camera(c, r, grid_k(self.k, w), w, h)
        out = np.zeros((h, w, 3), "f")
        z = np.zeros((h, w), "f")
        if kind in ("point", "gauss"):
            rad = float(m["voxel"]) * 0.6 if kind == "gauss" else 0
            call(
                lib.splat,
                len(m["v"]),
                m["v"],
                m["color"],
                m["normal"],
                cam,
                ct.c_float(rad),
                out,
                z,
                np.zeros_like(z),
            )
        elif kind in ("mesh", "texture"):
            th, tw = self.tex.shape[:2]
            call(
                lib.triangles,
                len(m["tri"]),
                m["v"],
                m["color"],
                m["tri"],
                cam,
                self.uv,
                self.tex,
                tw if kind == "texture" else 0,
                th,
                out,
                z,
            )
        else:
            raise ValueError(kind)
        return out.round().clip(0, 255).astype("u1"), z


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        if name != "--preview":
            texture(*name.split("/"), preview="--preview" in sys.argv)
