"""Контрольный стенд. Сохраняет время отдельно от закрытой разметки."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(".lab/dust2")
Z = ROOT / "lattice"
REPEAT = "--repeat" in sys.argv
PREFIX = "new2" if REPEAT else "new"
SITES = ("court", "vault", "mid")


def plan(site):
    from regions import RasterGraph
    from scipy import ndimage as nd
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(90771 + REPEAT * 27811 + SITES.index(site))
    h = ROOT / "topology" / site
    f = np.load(h / "frame.npz")
    b = np.load(h / "eval/physical.npz")
    w = (np.indices(f["shape"]).transpose(1, 2, 0) * 0.1 + f["origin"]) @ b["rot"] * b[
        "scale"
    ] + b["translation"]
    lab, _ = nd.label(b["code"] == 4)
    free = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    v = np.load(ROOT / "atlas" / site / "eval/plan.npz")["poses"][:, :2]
    d = cKDTree(v).query(w)[0]
    free &= d >= 0.35
    for series in ["field", "field-second"] if site != "mid" else ["field"]:
        x = np.load(ROOT / series / site / "eval/probes.npz")["poses"]
        free &= cKDTree(x[:, :2]).query(w)[0] >= 0.2
    if REPEAT:
        prior = np.load(Z / ("new" + site) / "eval/poses.npy")
        free &= cKDTree(prior[:, :2]).query(w)[0] >= 0.2
    poses = []
    intervals = []
    for j in range(8):
        comp, _ = nd.label(free & (d <= (2.25 if j < 6 else 6)))
        sz = np.bincount(comp.ravel())[1:]
        ix = np.argsort(-sz)[j if j < 6 else j - 6] + 1
        g = RasterGraph(comp == ix)
        current = rng.integers(len(g.ij))
        path = [g.ij[current]]
        while len(path) < 690:
            distance = dijkstra(g.graph, indices=current)
            end = rng.choice(np.flatnonzero(distance >= np.quantile(distance, 0.9)))
            path.extend(g.path(current, end)[1:])
            current = end
        k = np.arange(150)
        # Интервалы в секундах симуляции. Скорость меняется независимо от частоты камеры.
        dt = rng.choice([0.08, 0.12, 0.20, 0.32], len(k))
        dt[::41] = 0.65
        t = np.cumsum(dt)
        speed = 0.48 + 0.31 * np.sin(t * 0.57 + j)
        speed[30:38] = 0
        steps = np.rint(np.cumsum(speed * dt) / 0.1).astype(int)
        ij = np.array(path)[steps]
        yaw = (
            rng.uniform(-np.pi, np.pi)
            + (-1) ** j * 0.33 * t
            + 0.67 * np.sin(t * 0.73 + j)
        )
        height = b["floor"][tuple(ij.T)] + 0.54 + 0.03 * np.sin(0.44 * t + j)
        poses.append(
            np.c_[
                w[tuple(ij.T)], height, yaw, np.deg2rad(3 + 10 * np.cos(t * 0.56 + j))
            ]
        )
        intervals.append(dt)
    poses = np.vstack(poses)
    dest = Z / (PREFIX + site)
    (dest / "eval").mkdir(parents=True, exist_ok=True)
    file = dest / "eval/poses.npy"
    if file.exists():
        np.testing.assert_array_equal(np.load(file), poses)
    np.save(file, poses)
    np.save(dest / "dt.npy", np.concatenate(intervals))
    print(site, len(poses))


def render():
    import cv2
    from raster import Raster, optical
    from sample import stress

    cv2.setNumThreads(1)
    cam = Raster()
    for j, site in enumerate(SITES):
        p = Z / (PREFIX + site)
        (p / "rgb").mkdir(exist_ok=True)
        for i, v in enumerate(np.load(p / "eval/poses.npy")):
            frame = cam.capture(v[:3], optical(*v[3:]), False)[0][:, :, ::-1]
            if i // 150 % 2:
                frame = stress(frame, 487333 + REPEAT * 10000 + j * 1200 + i)
            # Непрозрачная заслонка с шумом, никакой передачи номера события локализатору.
            if i // 150 in (1, 4, 7) and 60 <= i % 150 < 75:
                frame = np.random.default_rng(
                    87112 + REPEAT * 10000 + 1200 * j + i
                ).integers(18, 25, frame.shape, dtype="uint8")
            if not cv2.imwrite(str(p / "rgb" / f"{i:05}.png"), frame):
                raise OSError(p)
        print(site, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for s in SITES:
            plan(s)
    else:
        render()
