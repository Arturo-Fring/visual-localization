"""Независимый контроль сетки по пропущенным кадрам, между ключевыми видами."""

import json

import numpy as np
from common import D
from scipy.spatial import cKDTree
from space import grid


def depth(ids):
    for i in ids:
        z = np.load(D / "z" / f"{i:05}.npy").astype("f")
        yield z, np.ones_like(z)


def classify(counts):
    free, hit = counts.T
    return (free >= 3) & (free > 4 * hit), (hit >= 2) & (hit >= free)


def stats(xy, c, refxy, refc):
    free, hit = classify(c)
    f, h = classify(refc)
    free_set = set(map(tuple, xy[free]))
    true = set(map(tuple, refxy[f]))
    walls = set(map(tuple, refxy[h]))
    known = free_set & (true | walls)
    dist = cKDTree(refxy[h]).query(xy[hit])[0]
    return {
        "free": int(free.sum()),
        "hits": int(hit.sum()),
        "ref_free": int(f.sum()),
        "ref_hits": int(h.sum()),
        "known_free": len(known),
        "false_clear": len(free_set & walls),
        "recall": len(free_set & true) / len(true),
        "precision": len(free_set & true) / len(known),
        "wall_near": float(np.mean(dist <= 2)),
        "wall_recall": float(np.mean(cKDTree(xy[hit]).query(refxy[h])[0] <= 2)),
    }


if __name__ == "__main__":
    from evaluate import align, rotation, truth

    tr, _ = align("loops")
    s, r, t = tr
    cfg = np.load(D / "grid_pix_layer_0.45.npz")
    origin, B, pitch = cfg["origin"], cfg["B"], float(cfg["pitch"])
    poses = truth("loops")

    def poses_at(ids):
        g = poses[ids]
        return np.concatenate(
            [r @ rotation(g), ((g[:, :3] - t) @ r.T / s)[:, :, None]], axis=2
        )

    ids = np.arange(4, len(poses), 8)
    refxy, refc = grid(
        poses_at(ids), ((z / s, c) for z, c in depth(ids)), origin, B, pitch
    )
    np.savez(D / "eval/target.npz", xy=refxy, votes=refc)
    sfm = np.load(D / "loops/sparse.npz")
    ok = sfm["valid"]
    # Для контроля RGB-D используем собственную оценку масштаба.
    zscale = np.median(np.load(D / "depth/scale.npz")["scales"])
    xy, c = grid(
        sfm["T"][ok],
        ((z / zscale, conf) for z, conf in depth(sfm["ids"][ok])),
        origin,
        B,
        pitch,
    )
    res = {"pitch_m": pitch * s, "depth": stats(xy, c, refxy, refc)}
    for path in sorted(D.glob("grid_*.npz")):
        data = np.load(path)
        res[path.stem] = stats(data["xy"], data["votes"], refxy, refc)
    print(res)
    (D / "eval/grid.json").write_text(json.dumps(res, indent=2))
