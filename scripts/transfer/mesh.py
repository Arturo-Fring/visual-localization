"""Подготовка текстур Replica. Разбиение по алгоритму ReplicaSDK, PTexLib.cpp."""

import ctypes
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

ROOT = Path(".lab/transfer")


def morton(x):
    out = np.zeros(len(x), dtype="u4")
    for axis in range(3):
        for bit in range(10):
            out |= ((x[:, axis] >> bit) & 1) << (3 * bit + axis)
    return out


def prepare(site):
    p = ROOT / site
    params = json.loads((p / "textures/parameters.json").read_text())
    ply = PlyData.read(
        p / "mesh.ply",
        known_list_len={"face": {"vertex_indices": 4, "vertex_index": 4}},
    )
    vertices = np.array([ply["vertex"][a] for a in ("x", "y", "z")], dtype="f").T.copy()
    faces = np.array(ply["face"][ply["face"].data.dtype.names[0]], "u4")
    assert faces.shape[1] == 4
    code = morton(
        ((vertices - vertices.min(0)) / np.float32(params["splitSize"])).astype("u4")
    )
    key = code[faces].min(1)
    order = np.empty_like(key)
    lib = ctypes.CDLL(str(ROOT / "order.so"))
    lib.order_faces(
        ctypes.c_void_p(key.ctypes.data), ctypes.c_void_p(order.ctypes.data), len(key)
    )
    counts = np.unique(key, return_counts=True)[1]
    assert len(counts) == len(list((p / "textures").glob("*.hdr")))
    dim = []
    for i, n in enumerate(counts):
        path = p / "textures" / f"{i}-color-ptex.hdr"
        width = int(np.sqrt(path.stat().st_size / 6))
        assert (
            width**2 * 6 == path.stat().st_size
            and width**2 >= n * params["tileSize"] ** 2
        )
        dim.append(width)
    print(
        site,
        len(vertices),
        len(faces),
        len(counts),
        vertices.min(0),
        vertices.max(0),
        flush=True,
    )
    lo, hi = np.percentile(vertices[:, 2], [0.5, 99.5])
    bins = np.arange(lo - 0.1, hi + 0.1, 0.01)
    hist = np.histogram(vertices[:, 2], bins)[0]
    z = bins[np.argmax(hist * (bins[:-1] < lo + 0.75))] + 0.005
    # У скана наклон пола около градуса. Совмещаем нормаль пола с осью Z
    # только в стенде, до построения сетки и съёмки. Меняем ориентацию всего меша.
    a = vertices[::8].astype(float)
    design = np.c_[a[:, :2], np.ones(len(a))]
    use = np.abs(a[:, 2] - z) < 0.12
    for _ in range(6):
        coef = np.linalg.lstsq(design[use], a[use, 2], rcond=None)[0]
        use = np.abs(design @ coef - a[:, 2]) < 0.025
    up = np.r_[-coef[:2], 1.0]
    up /= np.linalg.norm(up)
    side = np.cross([0, 1, 0], up)
    side /= np.linalg.norm(side)
    vertices = vertices @ np.array([side, np.cross(up, side), up], "f").T
    z = coef[2] * up[2]
    origin = np.floor(vertices[:, :2].min(0)) - 1
    shape = np.ceil((vertices[:, :2].max(0) + 1 - origin) / 0.05).astype(int)
    print("floor", z, "height", lo, hi, "shape", shape, flush=True)
    np.savez(
        p / "mesh.npz",
        v=vertices,
        q=faces[order],
        counts=counts,
        width=dim,
        tile=params["tileSize"],
        origin=origin,
        z=z,
        shape=shape,
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
