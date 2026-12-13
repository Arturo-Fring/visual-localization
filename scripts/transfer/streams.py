"""Новые траектории и помехи для независимых проверок. Позы только в eval."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(".lab/transfer")
from workspace import sites

COUNT = 120


def plan(site, stages=("dev", "test"), *, output=ROOT, offset=0):
    from regions import RasterGraph, component
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from survey import domain

    nav = dict(np.load(ROOT / site / "nav.npz"))
    d = nav["d"][::2, ::2]
    base = component(d >= 0.45)
    grid = RasterGraph(base, 1 + (0.5 / np.maximum(d, 0.45)) ** 2)
    xy = grid.ij * 0.1 + nav["origin"]
    unknown = site == sites(stages[0])[-1]
    if not unknown:
        survey = np.load(ROOT / "atlas" / site / "eval/survey.npy")
        delta = cKDTree(survey[:, :2]).query(xy)[0]
        area = domain(site)[1][::2, ::2][base]
    else:
        area = np.ones(len(xy), bool)
        delta = np.ones(len(xy))
    for stage in stages:
        rng = np.random.default_rng(
            116287
            + offset
            + 12893 * (stage == "stress")
            + sites(stage).index(site) * 199
            + (stage == "test") * 3449
        )
        out = output / stage / site
        (out / "eval").mkdir(exist_ok=True, parents=True)
        poses = []
        intervals = []
        used = []
        for run in range(5 if unknown else 10):
            allowed = area & (delta > 0.3)
            if site == "office" and run >= 8:
                allowed = (~area) & (delta > 1) & (delta < 5 if run == 8 else delta > 8)
            if stage == "stress" and site == "office":
                # Старт у выхода с видом в сторону обследованной зоны.
                allowed = (~area) & (delta > 0.5) & (delta < 2.5)
            options = np.flatnonzero(allowed)
            if not len(options):
                options = np.flatnonzero(area)
            options = rng.choice(options, min(len(options), 128), replace=False)
            k = (
                options[0]
                if not used
                else options[cKDTree(used).query(xy[options])[0].argmax()]
            )
            used.append(xy[k])
            chain = [grid.ij[k]]
            while len(chain) < 300:
                dist = dijkstra(grid.graph, indices=k)
                possible = np.flatnonzero((dist > np.quantile(dist, 0.64)) & area)
                if not len(possible):
                    possible = np.flatnonzero(dist >= np.quantile(dist, 0.8))
                goal = int(rng.choice(possible))
                chain.extend(grid.path(k, goal)[1:])
                k = goal
            dt = rng.choice([0.08, 0.12, 0.20, 0.32], COUNT)
            dt[15::37] = 0.65
            t = np.cumsum(dt)
            speed = 0.42 + 0.31 * np.sin(0.6 * t + run)
            speed[39:45] = 0
            steps = np.rint(np.cumsum(speed * dt) / 0.1).astype(int)
            loc = np.array(chain)[steps] * 0.1 + nav["origin"]
            # Независимые смещения от дискретных центров, без перетасовки RGB.
            loc += rng.uniform(-0.012, 0.012, size=2)
            yaw = (
                rng.uniform(-np.pi, np.pi)
                + (-1) ** run * 0.32 * t
                + 0.7 * np.sin(0.72 * t + run)
            )
            if stage == "stress" and site == "office":
                anchor = survey[cKDTree(survey[:, :2]).query(loc[0])[1], :2] - loc[0]
                yaw = (
                    np.arctan2(anchor[1], anchor[0])
                    + (-1) ** run * 0.12 * t
                    + 0.45 * np.sin(0.61 * t + run)
                )
            pitch = np.deg2rad(3 + 10 * np.sin(0.54 * t + run))
            height = nav["z"] + 0.55 + 0.055 * np.cos(0.48 * t + 0.7 * run)
            poses.append(np.c_[loc, height, yaw, pitch])
            intervals.append(dt)
        file = out / "eval/poses.npy"
        if file.exists():
            np.testing.assert_array_equal(np.load(file), np.vstack(poses))
        np.save(file, np.vstack(poses))
        np.save(out / "dt.npy", np.concatenate(intervals))
        print(stage, site, len(poses), round(np.sum(intervals), 2), flush=True)


def capture(site, stages=("dev", "test"), *, output=ROOT, offset=0):
    import cv2
    from raster import optical
    from render import camera
    from sample import stress

    cv2.setNumThreads(1)
    cam = camera(site)
    for stage in stages:
        out = output / stage / site
        (out / "rgb").mkdir(exist_ok=True)
        poses = np.load(out / "eval/poses.npy")
        for i, p in enumerate(poses):
            dest = out / "rgb" / f"{i:05}.png"
            if dest.exists():
                continue
            rgb, _ = cam.capture(p[:3], optical(*p[3:]), False)
            frame = rgb[:, :, ::-1].copy()
            run, t = divmod(i, COUNT)
            seed = (
                93591
                + offset
                + 94437 * (stage == "frontier")
                + 56123 * (stage == "stress")
                + (stage == "test") * 12300
                + sites(stage).index(site) * 2360
                + i
            )
            if run % 2:
                frame = stress(frame, seed)
            if run in (2, 3, 6, 7):
                # Сдвиг освещённости и движущееся непрозрачное препятствие в кадре.
                frame = np.clip(
                    frame.astype("f") * (0.62 + 0.23 * np.sin(t * 0.05)), 0, 255
                ).astype("u1")
                col = int(410 * t / COUNT)
                frame[95:, col : col + 70] = [77, 64, 59]
            if run in (1, 6) and 53 <= t < 68:
                frame = np.random.default_rng(seed).integers(
                    18, 25, frame.shape, dtype="u1"
                )
            if not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(dest)
        print(stage, site, len(poses), flush=True)


if __name__ == "__main__":
    (plan if sys.argv[1] == "plan" else capture)(
        sys.argv[2], sys.argv[3:] or ("dev", "test")
    )
