"""Слой поз и наблюдений COLMAP. Удаление скачков только по реконструкции."""

import sys

import numpy as np
import pycolmap as pc
from common import D, key


def extract(tag):
    root = D / tag
    models = [pc.Reconstruction(f) for f in (root / "sfm").glob("*") if f.is_dir()]
    model = max(models, key=lambda m: m.num_reg_images())
    folder = "control_rgb" if tag == "control" else "rgb"
    frames = sorted(model.images.values(), key=lambda i: i.name)
    ids = np.array([int(im.name[:-4]) for im in frames])
    T = np.array([im.cam_from_world().inverse().matrix() for im in frames])
    step = np.linalg.norm(np.diff(T[:, :, 3], axis=0), axis=1)
    if tag == "control":
        # Известно только, что каждая серия из 12 ракурсов снята из одной точки.
        centers = np.array(
            [np.median(T[ids // 12 == i // 12, :, 3], axis=0) for i in ids]
        )
        spread = np.median(np.linalg.norm(centers - np.median(centers, axis=0), axis=1))
        mask = np.linalg.norm(T[:, :, 3] - centers, axis=1) < 0.05 * spread
    else:
        normal = step / np.diff(ids) < np.median(step / np.diff(ids)) * 1.8
        mask = np.r_[True, normal] & np.r_[normal, True]
    records = []
    for j, im in enumerate(frames):
        if not mask[j]:
            continue
        obs = np.asarray(im.get_observation_point2D_idxs(), int)
        if not len(obs):
            continue
        tracks = np.array([im.point2D(o).point3D_id for o in obs])
        lm = [model.points3D[t] for t in tracks]
        pos = np.asarray([pt.xyz for pt in lm])
        length = np.array([pt.track.length() for pt in lm])
        err = np.array([pt.error for pt in lm])
        uv, d = key(ids[j], folder)
        records.append(
            (pos, d[obs], uv[obs], tracks, length, err, np.full(len(obs), j))
        )
    data = dict(
        zip(
            ["xyz", "d", "uv", "track", "length", "error", "view"],
            map(np.concatenate, zip(*records)),
        )
    )
    np.savez(root / "sparse.npz", ids=ids, T=T, valid=mask, **data)
    print(tag, len(ids), mask.sum(), len(data["xyz"]), len(set(data["track"])))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        extract(tag)
