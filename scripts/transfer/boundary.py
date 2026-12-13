"""Досъёмка Office. Для выхода за границу оператор указывает доступные станции."""

import sys

import numpy as np
from workspace import ROOT

BANK = ROOT / "boundary"
TAGS = ("alias", "uniform", "edge", "outside")
N = 90


def plan():
    from evaluate_transfer import alignment
    from regions import component
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree, distance
    from scipy.stats import rankdata

    root = ROOT / "metric"
    h = root / "topology/office"
    f = np.load(h / "frame.npz")
    labels = np.load(h / "regions.npz")["labels"]
    survey = np.load(ROOT / "atlas/office/eval/survey.npy")[f["ids"]]
    xy = f["xyz"][:, :2]
    vec = np.load(h / "ref_salad.npy")
    sim = vec @ vec.T
    sim[distance.cdist(xy, xy) <= 2] = -np.inf
    dist = distance_transform_edt(labels >= 0)
    ij = np.rint((xy - f["origin"]) / 0.1).astype(int)
    # Равный вес рангов близости к границе и сходства с удалённым видом.
    score = rankdata(sim.max(1)) * rankdata(-dist[tuple(ij.T)])
    eligible = np.flatnonzero(labels[tuple(ij.T)] >= 0)
    rng = np.random.default_rng(12807)
    views = []
    local = []
    for order in (eligible[np.argsort(-score[eligible])], rng.permutation(eligible)):
        selected = []
        for i in order:
            if selected and np.linalg.norm(xy[selected] - xy[i], axis=1).min() < 0.5:
                continue
            selected.append(i)
            if len(selected) == N:
                break
        assert len(selected) == N
        local.append(xy[selected])
        views.append(survey[selected, :4])
    # Здесь симулятор играет роль оператора. Во внешний банк попадут только RGB.
    nav = np.load(ROOT / "office/nav.npz")
    r, t, _ = alignment(root, "office")
    pos = np.argwhere(component(nav["d"] >= 0.45)) * nav["step"] + nav["origin"]
    points = (pos - t) @ r.T
    gap = cKDTree(np.argwhere(labels >= 0) * 0.1 + f["origin"]).query(points)[0]
    for mask in ((gap > 0.25) & (gap <= 1.5), gap > 0.25):
        options = np.flatnonzero(mask)
        print(len(options))
        # Равномерное покрытие предложенной оператором области.
        ids = [int(rng.choice(options))]
        d = np.full(len(options), np.inf)
        for _ in range(N - 1):
            d = np.minimum(d, np.linalg.norm(pos[options] - pos[ids[-1]], axis=1))
            ids.append(int(options[d.argmax()]))
        assert len(set(ids)) == N
        local.append(points[ids])
        delta = xy[cKDTree(xy).query(points[ids])[1]] @ r + t - pos[ids]
        views.append(
            np.c_[
                pos[ids],
                np.full(N, nav["z"] + 0.55),
                np.arctan2(delta[:, 1], delta[:, 0]),
            ]
        )
    poses = np.repeat(np.vstack(views), 2, axis=0)
    poses[:, 3] += np.tile(np.deg2rad([-40, 40]), len(poses) // 2)
    (BANK / "eval").mkdir(parents=True, exist_ok=True)
    np.savez(BANK / "eval/plan.npz", poses=poses, local=local)


def capture():
    import cv2
    from raster import optical
    from render import camera

    cam = camera("office")
    (BANK / "rgb").mkdir(exist_ok=True)
    for i, p in enumerate(np.load(BANK / "eval/plan.npz")["poses"]):
        rgb, _ = cam.capture(p[:3], optical(p[3], np.deg2rad(3)), False)
        if not cv2.imwrite(str(BANK / "rgb" / f"{i:05}.png"), rgb[:, :, ::-1]):
            raise OSError(i)


if __name__ == "__main__":
    (plan if sys.argv[1] == "plan" else capture)()
