"""Изолированные корни входных измерений. Для RGB и стерео глубина создаётся с нуля."""

import os
from pathlib import Path

import numpy as np

ROOT = Path(".lab/room")
OLD = Path(".lab/transfer")
SITES = ("office", "apartment_0")


def source(site):
    if site == "court":
        return Path(".lab/dust2/atlas/court")
    return OLD / "atlas" / site


def link(p, q):
    if p.is_symlink() or p.exists():
        if p.resolve() != q.resolve():
            raise FileExistsError(p)
    else:
        p.symlink_to(os.path.relpath(q, p.parent))


def inputs(mode, site):
    src = source(site)
    p = ROOT / mode / "atlas" / site
    p.mkdir(parents=True, exist_ok=True)
    for name in ("rgb", "keys", "K.npy", "appearance.npz"):
        if (src / name).exists():
            link(p / name, src / name)
    if site != "court":
        # Во всех конфигурациях одни и те же предложения пар по левым RGB.
        link(p / "loops", src / ("finite" if site == "apartment_0" else "loops"))
    if mode == "rgbd":
        if site == "court":
            raise ValueError("У Atlas другой формат глубины")
        link(p / "depth", src / "depth")
    else:
        if (p / "depth").is_symlink():
            raise ValueError("В режиме без датчика нельзя подключать внешнюю глубину")
        (p / "depth").mkdir(exist_ok=True)
    return p


def store(path, z):
    a = np.where(np.isfinite(z) & (z > 0.15) & (z < 60), z, 0.0)
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, np.rint(a * 1000).astype("u2"))
    temp.replace(path)


MODES = {
    "stereo": "sgbm_cov_strict_seed_regular",
    "sensor": "rgbd_seed",
    "neural": "ffs_cov_planes_seed_regular",
    "single": "floor_cov_planes_seed_regular",
}


def bundle(mode, site):
    return ROOT / "maps" / mode / site


def survey(mode, site):
    if mode == "dust":
        return source(site)
    if mode == "sfm":
        mode = "single"
    return ROOT / MODES[mode] / "atlas" / site


def depth(mode, site, i):
    p = survey(mode, site)
    if mode == "dust":
        with np.load(p / "z_refine_pix" / f"depth{i:05}.npz") as a:
            z = a["z"].astype("f")
        return z * float(np.load(bundle(mode, site) / "frame.npz")["scale"])
    return np.load(p / "depth" / f"{i:05}.npy").astype("f") * 0.001


def grid_k(k, w):
    out = k.astype(float).copy()
    out[:2, 2] += 0.5
    out[:2] *= w / 480
    out[:2, 2] -= 0.5
    return out
