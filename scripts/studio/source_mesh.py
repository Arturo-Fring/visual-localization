"""Контрольный меш из исходных ресурсов только для просмотра. Координаты в системе ROOM."""

import sys

import cv2
import numpy as np
from catalog import paths
from control import align
from room_data import OLD


def gltf(site, transform, lo, hi, *, select=None):
    from raster import RAW, geometry, load_export

    filename = (
        RAW / "de_dust2.gltf" if site == "court" else OLD / site / "cs_office.gltf"
    )
    model, buf, _ = load_export(filename)
    groups = {}
    for vertices in geometry(model, buf):
        mat = int(vertices[0, 5])
        if model["materials"][mat]["name"] == "dust_001b":
            continue
        v = vertices.reshape(-1, 3, 7)
        xyz = transform(v[:, :, :3])
        keep = ((xyz.min(1) <= hi) & (xyz.max(1) >= lo)).all(1)
        if select is not None:
            keep &= select(xyz)
        if not keep.any():
            continue
        v = v[keep]
        v[:, :, :3] = xyz[keep]
        groups.setdefault(mat, []).append(v)
    # Повторяющиеся UV из glTF разворачиваем внутри каждой плитки.
    side = int(np.ceil(np.sqrt(len(groups))))
    size = min(384, 4096 // side)
    texture = np.zeros((side * size, side * size, 3), "u1")
    verts = []
    uvs = []
    for j, (mat, rows) in enumerate(groups.items()):
        v = np.vstack(rows)
        props = model["materials"][mat]["pbrMetallicRoughness"]
        ix = props.get("baseColorTexture", {}).get("index")
        color = np.sqrt(props.get("baseColorFactor", [1] * 4)[:3])
        im = np.full((2, 2, 3), 255, "u1")
        if ix is not None:
            uri = model["images"][model["textures"][ix]["source"]]["uri"]
            im = cv2.imread(str(filename.parent / uri), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(uri)
            im = im[:, :, ::-1].copy()
        uv = v[:, :, 3:5]
        uv -= np.floor(uv.min(1, keepdims=True))
        extent = np.ceil(uv.max((0, 1))).clip(1, 24)
        uv = np.minimum(uv / extent, 1)
        y, x = divmod(j, side)
        b, a = np.indices((size, size), dtype="f")
        xx = (a - 1.5) / (size - 4) * extent[0] * im.shape[1] - 0.5
        yy = (b - 1.5) / (size - 4) * extent[1] * im.shape[0] - 0.5
        tile = cv2.remap(im, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        texture[y * size : (y + 1) * size, x * size : (x + 1) * size] = np.clip(
            tile * color, 0, 255
        )
        verts.append(v[:, :, :3].reshape(-1, 3))
        uvs.append(
            ((uv * (size - 4) + 2 + np.array([x, y]) * size) / (side * size)).astype(
                "f"
            )
        )
    v = np.vstack(verts)
    return (
        v,
        np.arange(len(v), dtype="i4").reshape(-1, 3),
        np.full(v.shape, 255, "u1"),
        np.vstack(uvs),
        texture,
    )


def replica(transform, lo, hi):
    # PTex хранит отдельную плитку на каждую из миллионов граней. Для просмотра
    # объединяем вершины внутри 3 см, усредняя цвет центральных текселей граней.
    folder = OLD / "apartment_0"
    mesh = dict(np.load(folder / "mesh.npz"))
    v = transform(mesh["v"]).astype("f")
    cell = 0.03
    ij = np.floor((v - lo) / cell).astype("i4")
    valid = ((v >= lo) & (v <= hi)).all(1)
    dims = np.ceil((hi - lo) / cell).astype(int) + 1
    key = np.ravel_multi_index(ij[valid].T, dims)
    labels, inv = np.unique(key, return_inverse=True)
    mid = np.full(len(v), -1, "i4")
    mid[valid] = inv
    count = np.bincount(inv)
    points = np.stack(
        [np.bincount(inv, weights=a) / count for a in v[valid].T], 1
    ).astype("f")
    color = np.zeros((len(labels), 3))
    amount = np.zeros(len(labels))
    start = 0
    faces = []
    size = int(mesh["tile"])
    for i, (n, width) in enumerate(zip(mesh["counts"], mesh["width"], strict=True)):
        width = int(width)
        q = mid[mesh["q"][start : start + n]]
        start += n
        good = np.where((q >= 0).all(1))[0]
        if not len(good):
            continue
        q = q[good]
        file = folder / "textures" / f"{i}-color-ptex.rgb8"
        image = np.memmap(file, "u1", "r", shape=(width, width, 3))
        y, x = divmod(good, width // size)
        rgb = image[y * size + size // 2, x * size + size // 2].astype("f") / 255
        rgb = np.clip((rgb**1.6969 * 4) ** (1 / 1.6969) * 255, 0, 255)
        for corner in q.T:
            np.add.at(amount, corner, 1)
            np.add.at(color, corner, rgb)
        faces.extend([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    tri = np.vstack(faces)
    tri = tri[(np.diff(np.sort(tri, axis=1), axis=1) > 0).all(1)]
    tri = np.unique(tri, axis=0)
    color = (color / amount[:, None].clip(1)).astype("u1")
    return (
        points,
        tri,
        color,
        np.full((len(tri), 3, 2), -1, "f"),
        np.zeros((1, 1, 3), "u1"),
    )


def run(key):
    p, out, mode, site = paths(key)
    out.mkdir(exist_ok=True, parents=True)
    r, t, _ = align(mode, site)

    def transform(v):
        return (v - t) @ r.T

    f = np.load(p / "frame.npz")
    lo = np.r_[f["xyz"][:, :2].min(0) - 2, -1.05]
    hi = np.r_[f["xyz"][:, :2].max(0) + 2, 4.0 if site == "court" else 3.2]
    base = {"office": "office", "court": "dust", "apartment_0": "replica"}[site]
    if base != key:
        _, ref, m, _ = paths(base)
        r0, t0, _ = align(m, site)
        raw = np.load(ref / "original.npz")
        v = transform(raw["v"] @ r0 + t0).astype("f")
        tri, color, uv, tex = [raw[k] for k in ("tri", "color", "uv", "tex")]
    elif site == "apartment_0":
        v, tri, color, uv, tex = replica(transform, lo, hi)
    else:
        v, tri, color, uv, tex = gltf(site, transform, lo, hi)
    print(key, len(v), len(tri), tex.shape, flush=True)
    np.savez(out / "original.npz", v=v, tri=tri, color=color, uv=uv, tex=tex)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        run(name)
