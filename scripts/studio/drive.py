"""Новые проезды на стороне симулятора. Выход датчика — только RGB с временем."""

import sys

import numpy as np
from catalog import BASE, SCENES
from room_data import OLD


def plan(site, seed=141214, root=BASE):
    from regions import RasterGraph, component
    from scipy import ndimage as nd
    from scipy.sparse.csgraph import dijkstra
    from survey import domain

    rng = np.random.default_rng(seed + SCENES.index(site))
    if site == "court":
        p = OLD.parent / "dust2/topology/court"
        audit = dict(np.load(p / "eval/physical.npz"))
        mask = component(audit["code"] == 4)
        origin = np.load(p / "frame.npz")["origin"]
        step = 0.1
    else:
        nav, mask = domain(site)
        mask = component(mask[::2, ::2])
        origin = nav["origin"]
        step = 0.1
    distance = nd.distance_transform_edt(mask)
    grid = RasterGraph(mask, 1 + 1 / np.maximum(distance, 1) ** 2)
    k = int(rng.integers(len(grid.ij)))
    points = [grid.ij[k]]
    while len(points) < 1900:
        d = dijkstra(grid.graph, indices=k)
        k2 = int(rng.choice(np.flatnonzero(d > np.quantile(d, 0.72))))
        points.extend(grid.path(k, k2)[1:])
        k = k2
    ij = np.array(points, float)
    # Сглаживание допускается только внутри контрольного коридора.
    for width in (2.0, 1.0, 0.5):
        a = nd.gaussian_filter1d(ij, width, axis=0)
        if mask[tuple(np.rint(a).astype(int).T)].all():
            ij = a
            break
    t = np.arange(1800) / 8.0
    speed = 0.47 + 0.14 * np.sin(t * 0.29) + 0.095 * np.cos(t * 0.09)
    speed *= 1 - 0.98 * np.exp(-(((t % 54 - 23) / 2) ** 2))
    arc = np.r_[0, np.cumsum(speed[:-1] / 8 / step)]
    loc = np.stack([np.interp(arc, np.arange(len(ij)), k) for k in ij.T], 1)
    check = np.rint(loc).astype(int)
    if not mask[tuple(check.T)].all():
        # При срезании угла возвращаемся на исходную осевую траекторию.
        loc = np.stack(
            [np.interp(arc, np.arange(len(points)), k) for k in np.array(points).T], 1
        )
        check = np.rint(loc).astype(int)
    assert mask[tuple(check.T)].all()
    xy = loc * step + origin
    if site == "court":
        xy = xy @ audit["rot"] * audit["scale"] + audit["translation"]
        floor = nd.gaussian_filter1d(audit["floor"][tuple(check.T)], 3)
    else:
        floor = float(nav["z"])
    v = nd.gaussian_filter1d(xy, 5, order=1, axis=0)
    yaw = nd.gaussian_filter1d(np.unwrap(np.arctan2(v[:, 1], v[:, 0])), 10)
    yaw += 0.42 * np.sin(0.43 * t) + 0.18 * np.cos(0.17 * t)
    pitch = 0.08 + 0.112 * np.cos(0.32 * t)
    poses = np.c_[xy, floor + 0.55 + 0.026 * np.sin(0.67 * t), yaw, pitch]
    assert np.isfinite(poses).all()
    folder = root / "drives" / site
    (folder / "eval").mkdir(parents=True, exist_ok=True)
    file = folder / "eval/poses.npy"
    if file.exists():
        np.testing.assert_allclose(np.load(file), poses, atol=1e-10)
    np.save(file, poses)
    np.save(folder / "dt.npy", np.full(len(t), 0.125))
    print(
        site,
        len(t),
        np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(),
        np.max(np.abs(np.diff(yaw))) * 8,
    )


def render(site):
    import cv2
    from raster import Raster, optical
    from render import camera

    folder = BASE / "drives" / site
    dest = folder / "rgb"
    dest.mkdir(exist_ok=True)
    cam = Raster() if site == "court" else camera(site)
    for i, p in enumerate(np.load(folder / "eval/poses.npy")):
        f = dest / f"{i:05}.png"
        if f.exists():
            continue
        rgb, _ = cam.capture(p[:3], optical(*p[3:]), False)
        if not cv2.imwrite(
            str(dest / "next.png"), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(f)
        (dest / "next.png").replace(f)
    print(site, i + 1, flush=True)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        (plan if sys.argv[1] == "plan" else render)(s)
