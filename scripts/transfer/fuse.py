"""Сборка 3D-треков из связанных наблюдений и измеренной глубины."""

import sys

import numpy as np
from field_data import rotations
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from workspace import ROOT


def make(site, version="metric"):
    source = ROOT / "atlas" / site
    folder = source / "metric"
    dest = ROOT / version / "atlas" / site / "clean"
    dest.mkdir(exist_ok=True, parents=True)
    data = dict(np.load(folder / "backproject.npz"))
    poses = np.load(folder / "sync.npz")["step1"]
    idx = np.arange(0, len(poses), 2)
    rot = rotations(poses[idx, 2], data["pitch"][idx])
    center = np.c_[poses[idx, :2], np.zeros(len(idx))]
    T = np.concatenate([rot, center[:, :, None]], axis=2)
    xyz = []
    desc = []
    uv = []
    for i, k in enumerate(idx):
        x = data["xyz"][data["offset"][k] : data["offset"][k + 1]]
        xyz.append(x @ rot[i].T + center[i])
        with np.load(source / "keys" / f"{k:05}.npz") as f:
            desc.append(f["d"])
            uv.append(f["p"])
    positions = np.vstack(xyz)
    counts = np.array(list(map(len, xyz)))
    offsets = np.cumsum(np.r_[0, counts])
    views = np.repeat(np.arange(len(idx)), counts)
    rows = []
    with np.load(folder / "measured.npz") as f:
        for i, e in enumerate(f["edges"][int(f["nseq"]) :]):
            ids = e[:2].astype(int) // 2
            rows.append(f[str(i)] + offsets[ids])
    u, v = np.vstack(rows).T
    # Ограничиваем слияние в пространстве и повторно проверяем после агрегирования.
    good = np.linalg.norm(positions[u] - positions[v], axis=1) < 0.06
    graph = csr_matrix(
        (np.ones(good.sum()), (u[good], v[good])), shape=(len(positions),) * 2
    )
    n, lab = connected_components(graph, directed=False)
    length = np.bincount(lab)
    mean = np.stack([np.bincount(lab, weights=a) / length for a in positions.T], axis=1)
    error = np.linalg.norm(positions - mean[lab], axis=1)
    # Повторные пиксели одного трека в одном виде не удваивают его поддержку.
    order = np.argsort(error)
    take = order[
        np.unique(lab[order].astype("i8") * len(idx) + views[order], return_index=True)[
            1
        ]
    ]
    take = np.sort(take[error[take] < 0.04])
    length = np.bincount(lab[take], minlength=n)
    take = take[length[lab[take]] >= 2]
    _, track = np.unique(lab[take], return_inverse=True)
    print(site, len(idx), len(take), len(np.unique(track)), flush=True)
    np.savez(
        dest / "sparse.npz",
        T=T,
        ids=idx,
        valid=np.ones(len(idx), bool),
        xyz=mean[lab[take]],
        uv=np.vstack(uv)[take],
        d=np.vstack(desc)[take],
        view=views[take],
        track=track,
        length=length[lab[take]],
        error=error[take],
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        make(s)
