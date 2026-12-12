"""Поле признаков из исходной карты. Не загружает ни тестовые виды, ни разметку."""

import numpy as np
from field_data import THIRD, D, H, P, field_pose
from scipy.spatial import cKDTree

BINS = 32
NAMES = [
    "coverage",
    "nearest",
    "density",
    "repeat",
    "margin",
    "reference_confusion",
    "tracks",
    "visible",
    "support",
    "repeatable",
    "close",
    "depth",
    "logdet",
    "weak_axis",
    "trace",
    "occupied",
    "angle_balance",
    "vertical",
    "clearance",
    "path_distance",
    "reference_spread",
]


def angle_diff(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def tracks(m):
    s = dict(np.load(D / "clean/sparse.npz"))
    assert np.array_equal(s["ids"][s["valid"]], m.ids[m.anchor])
    _, ix, length = np.unique(s["track"], return_index=True, return_counts=True)
    order = np.argsort(s["track"], kind="stable")
    # До пяти реальных точек зрения вдоль трека, крайние включены.
    starts = np.cumsum(length) - length
    samples = order[
        starts[:, None]
        + np.rint((length[:, None] - 1) * np.linspace(0, 1, 5)).astype(int)
    ]
    xyz = m.metric(s["xyz"][ix])
    cam = m.metric(s["T"][s["view"][samples], :, 3])
    return xyz, length, cam


def polar(center, landmarks, selection):
    xyz, length, cam = (v[selection] for v in landmarks)
    delta = xyz - center
    r = np.linalg.norm(delta, axis=1)
    pitch = np.arctan2(-delta[:, 2], np.linalg.norm(delta[:, :2], axis=1))
    use = (r > 0.25) & (r < 14) & (np.abs(pitch - np.deg2rad(3)) < np.deg2rad(32))
    r, delta, pitch, cam, length = [v[use] for v in (r, delta, pitch, cam, length)]
    if not len(r):
        return np.zeros((BINS, 12))
    ray = delta / r[:, None]
    yaw = np.arctan2(ray[:, 1], ray[:, 0])
    # Буфер глубины на разреженных ориентирах, угловая ячейка около двух градусов.
    az = np.floor((yaw + np.pi) * 96 / np.pi).astype(int) % 192
    el = np.floor((pitch + 0.65) * 28).astype(int)
    tile = az + 192 * el
    z = np.full(192 * 40, np.inf)
    np.minimum.at(z, tile, r)
    visible = r <= z[tile] * 1.10 + 0.15
    # Для близких ориентиров то же перемещение сильнее меняет точку зрения.
    baseline = np.min(np.sum((cam - center) ** 2, axis=2), axis=1)
    match = np.exp(-baseline / (2 * (0.22 * r) ** 2)) * visible
    # Линеаризация направления на ориентир, единичная угловая дисперсия.
    x, y, v = ray.T
    zero = np.zeros_like(x)
    cross = np.stack([zero, -v, y, v, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    tran = (np.eye(3) - ray[:, :, None] * ray[:, None, :]) / r[:, None, None]
    jac = np.concatenate([tran, cross], axis=2)
    info = jac.transpose(0, 2, 1) @ jac
    bins = np.rint(yaw * BINS / (2 * np.pi)).astype(int) % BINS
    count = np.unique(tile, return_index=True)[1]
    occupied = np.zeros_like(r)
    occupied[count] = 1
    vec = np.c_[
        np.ones_like(r),
        visible,
        match,
        match * (length >= 4),
        match * (r < 3),
        r * match,
        occupied,
        pitch * match,
        pitch**2 * match,
        np.cos(yaw) * match,
        np.sin(yaw) * match,
    ]
    features = np.c_[vec, info.reshape(-1, 36) * visible[:, None]]
    hist = np.stack(
        [np.bincount(bins, weights=w, minlength=BINS) for w in features.T], axis=1
    )
    total = hist[(np.arange(BINS)[:, None] + np.arange(-3, 4)) % BINS].sum(1)
    raw, vis, supp, rep, close, depth, occ, vert, vert2, c, s = total[:, :11].T
    f = total[:, 11:].reshape(-1, 6, 6)
    eig = np.maximum(np.linalg.eigvalsh(f), 0)
    den = np.maximum(supp, 1e-8)
    return np.c_[
        raw,
        vis,
        supp,
        rep,
        close,
        depth / den,
        np.log1p(eig).sum(1),
        eig[:, 0],
        eig.sum(1),
        occ,
        1 - np.hypot(c, s) / den,
        np.sqrt(np.maximum(0, vert2 / den - (vert / den) ** 2)),
    ]


def build():
    m, area, floor = field_pose()
    z = np.load(H / "regions.npz")
    # Шаг полметра, плюс опорные камеры. Вся таблица строится до открытия запросов.
    if THIRD:
        area = area | (np.load(H / "terrain.npz")["dist"] <= 2.6)
    ij = np.argwhere(area[::5, ::5]) * 5
    centers = np.c_[m.xy[tuple(ij.T)], floor[tuple(ij.T)] + 0.55]
    ref = m.xyz[m.anchor]
    centers = np.vstack([centers, ref])
    angles = np.arange(BINS) * 2 * np.pi / BINS
    a = m.angle()[m.anchor]
    dino = np.load(H / "ref_salad.npy")
    sim = dino @ dino.T
    sep = np.linalg.norm(ref[:, None, :2] - ref[None, :, :2], axis=2)
    confusion = np.where(sep > 2, sim, -1).max(1)
    margin = np.where((sep > 0.4) & (sep <= 2), sim, -1).max(1) - confusion
    spread = np.load(H / "shots.npz")["quality"]
    landmarks = tracks(m)
    tree = cKDTree(landmarks[0])
    feats = []
    for i, c in enumerate(centers):
        dp = np.linalg.norm(c[:2] - ref[:, :2], axis=1)
        cost = (dp / 0.852) ** 2 + (1 - np.cos(a - angles[:, None])) / (
            1 - np.cos(np.deg2rad(40))
        )
        w = np.exp2(-cost)
        nearest = cost.argmin(1)
        pos = m.cell(c[:2])
        field = polar(c, landmarks, tree.query_ball_point(c, 14))
        feats.append(
            np.c_[
                w.max(1),
                cost.min(1),
                w.sum(1),
                np.sum(cost < 2, axis=1),
                margin[nearest],
                confusion[nearest],
                field,
                np.broadcast_to(
                    [z["radius"][tuple(pos)], z["dist"][tuple(pos)]], (BINS, 2)
                ),
                spread[nearest],
            ]
        )
        if i % 500 == 0:
            print(D.name, i, len(centers), flush=True)
    v = np.array(feats, dtype="f")
    assert np.isfinite(v).all() and v.shape[-1] == len(NAMES)
    P.mkdir(parents=True, exist_ok=True)
    np.savez(
        P / "features.npz",
        x=v,
        names=NAMES,
        centers=centers,
        angles=angles,
        grid=len(ij),
        ij=ij,
    )
    print(P, v.shape, flush=True)


if __name__ == "__main__":
    build()
