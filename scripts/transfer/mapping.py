"""Сборка мест из реконструкции Motion и глубины обследования без служебных поз."""

import json
import sys

import cv2
import numpy as np
from workspace import ROOT, bind


def zimage(d, i):
    return np.load(d / "depth" / f"{i:05}.npy").astype("f") * 0.001


def make_frame(d, h, version):
    from prune import keep, save

    if version in ("motion", "finite"):
        bank = dict(
            np.load(
                ROOT
                / "atlas"
                / d.name
                / ("loops" if version == "motion" else "finite")
                / "sparse.npz"
            )
        )
        save(bank, keep(bank), "clean")
    b = dict(np.load(d / "clean/sparse.npz"))
    use = b["valid"]
    ids = b["ids"][use]
    t = b["T"][use]
    _, _, v = np.linalg.svd(t[:, :, 0], full_matrices=False)
    up = v[-1] * np.sign(-np.median(t[:, :, 1] @ v[-1]))
    a = t[0, :, 0].copy()
    a -= up * (a @ up)
    a /= np.linalg.norm(a)
    basis = np.stack([a, np.cross(up, a), up], axis=1)
    rot = basis.T @ t[:, :, :3]
    # Медиана отношений измеренного Z и глубины триангулированной точки.
    ratio = []
    for j in np.flatnonzero(use):
        k = b["view"] == j
        if not k.any():
            continue
        u, w = np.rint(b["uv"][k]).astype(int).T
        z = zimage(d, b["ids"][j])[w.clip(0, 359), u.clip(0, 479)]
        est = (b["xyz"][k] - b["T"][j, :, 3]) @ b["T"][j, :, 2]
        ok = (est > 0) & (z > 0.2) & (z < 12)
        if ok.any():
            ratio.append(np.median(z[ok] / est[ok]))
    scale = np.median(ratio) if version in ("motion", "finite") else 1.0
    xyz = t[:, :, 3] @ basis * scale
    center = np.median(xyz, axis=0)
    xyz -= center
    origin = np.floor(xyz[:, :2].min(0)) - 4
    shape = np.ceil((xyz[:, :2].max(0) + 4 - origin) / 0.1).astype(int)
    print(d.name, len(ids), scale, shape, np.percentile(ratio, [5, 50, 95]), flush=True)
    np.savez(
        h / "frame.npz",
        xyz=xyz,
        rot=rot,
        ids=ids,
        anchor=np.ones(len(ids), bool),
        origin=origin,
        shape=shape,
        basis=basis,
        center=center,
        scale=scale,
        height=np.full(len(ids), 0.55),
    )
    quality = []
    pts = b["xyz"] @ basis * scale - center
    for j in np.flatnonzero(use):
        p = pts[b["view"] == j]
        quality.append(
            np.sqrt(max(np.linalg.eigvalsh(np.cov(p.T))[0], 0)) if len(p) > 3 else 0.0
        )
    np.savez(h / "shots.npz", quality=quality)


def terrain_map(d, h, p):
    import regions
    import terrain
    from frame import Map

    m = Map()

    def depth(i):
        z = cv2.resize(zimage(d, i), (336, 252), interpolation=cv2.INTER_NEAREST_EXACT)
        return z / m.scale, np.ones_like(z)

    terrain.depth = depth
    terrain.build(sensor_depth=True)
    regions.build(stride=2)
    graph = json.loads((h / "graph.json").read_text())
    labels = np.load(h / "regions.npz")["labels"]
    xy = np.array([m.xy[labels == i].mean(0) for i in range(labels.max() + 1)])
    edges = np.asarray([e[:2] for e in graph["borders"]], int).reshape(-1, 2)
    np.savez(p / "attributes.npz", xy=xy, edges=edges)
    print(len(xy), "мест", np.sum(labels >= 0) * 0.01, "м²", flush=True)


def features(d, h, p):
    from forecast import build
    from frame import Map

    m = Map()
    a = np.load(d / "appearance.npz")
    sel = np.searchsorted(a["ids"], m.ids)
    np.testing.assert_array_equal(a["ids"][sel], m.ids)
    np.save(h / "ref_salad.npy", a["vec"][sel])
    np.savez(p / "semantic.npz", hist=a["hist"][sel])
    build()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    version, site, action = sys.argv[1:]
    args = bind(version, site)
    if action == "geometry":
        make_frame(*args[:2], version)
        terrain_map(*args)
    if action == "features":
        features(*args)
    if action == "actions":
        from strategy import design

        design(2, "full_trees")
