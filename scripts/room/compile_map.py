"""Общий формат карты для слоёв локализации и геометрии."""

import sys

import numpy as np
from room_data import MODES, ROOT, bundle, source


def monocular(b):
    t = b["T"][b["valid"]]
    up = np.linalg.svd(t[:, :, 0], full_matrices=False)[-1][-1]
    up *= np.sign(-np.median(t[:, :, 1] @ up))
    axis = t[0, :, 0].copy()
    axis -= up * (axis @ up)
    axis /= np.linalg.norm(axis)
    basis = np.stack([axis, np.cross(up, axis), up], 1)
    # Относительная высота каждой точки над плоскостью движения камеры.
    good = b["valid"][b["view"]] & (b["uv"][:, 1] > 250)
    h = ((b["T"][b["view"], :, 3] - b["xyz"]) @ up)[good]
    h = h[h > 0]
    # Ищем самую плотную полосу высот ниже камеры, игнорируя выбросы триангуляции.
    top = np.quantile(h, 0.95)
    hist, edges = np.histogram(h, range=(0, top * 1.25), bins=100)
    j = hist.argmax()
    values = h[(h >= edges[max(j - 1, 0)]) & (h <= edges[min(j + 2, 100)])]
    return basis, 0.55 / np.median(values), len(values) / len(h)


def run(mode, site):
    src = source(site)
    dst = bundle(mode, site)
    dst.mkdir(exist_ok=True, parents=True)
    k = np.load(src / "K.npy")
    if mode == "sfm":
        folder = src / ("finite" if site == "apartment_0" else "loops")
    elif mode == "dust":
        folder = src / "clean"
    else:
        folder = ROOT / MODES[mode] / "metric" / "atlas" / site / "clean"
    b = dict(np.load(folder / "sparse.npz"))
    valid = b["valid"]
    ids = b["ids"][valid]
    t = b["T"][valid]
    strength = 1.0
    if mode == "dust":
        f = dict(np.load(".lab/dust2/topology/court/frame.npz"))
        basis, scale, center = f["basis"], f["scale"], f["center"]
        cams, rot, shots = f["xyz"], f["rot"], f["ids"]
    else:
        basis, scale, strength = (
            monocular(b) if mode == "sfm" else (np.eye(3), 1.0, 1.0)
        )
        cams = t[:, :, 3] @ basis * scale
        center = np.median(cams, 0)
        cams -= center
        rot = basis.T @ t[:, :, :3]
        shots = ids
    np.savez(
        dst / "frame.npz",
        xyz=cams,
        rot=rot,
        ids=shots,
        K=k,
        scale=scale,
        basis=basis,
        center=center,
        support=strength,
    )
    use = valid[b["view"]]
    xyz = b["xyz"] @ basis * scale - center
    # Далёкие точки с плохо обусловленной триангуляцией не допускаются в индекс.
    delta = xyz - (b["T"][b["view"], :, 3] @ basis * scale - center)
    keep = use & (np.linalg.norm(delta, axis=1) < 20)
    _, track = np.unique(b["track"][keep], return_inverse=True)
    view = (np.cumsum(valid) - 1)[b["view"][keep]]
    np.savez(
        dst / "bank.npz",
        xyz=xyz[keep].astype("f"),
        view=view,
        track=track,
        d=b["d"][keep],
        uv=b["uv"][keep],
        ids=ids,
        cams=t[:, :, 3] @ basis * scale - center,
        rot=basis.T @ t[:, :, :3],
    )
    print(
        mode,
        site,
        len(shots),
        len(track),
        round(float(scale), 4),
        round(strength, 3),
        flush=True,
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        for s in ["court"] if m == "dust" else ["office", "apartment_0"]:
            run(m, s)
