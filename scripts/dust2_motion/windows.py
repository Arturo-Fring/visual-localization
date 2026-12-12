"""Последовательная склейка по общим камерам, без поз обследования."""

import sys

import numpy as np
from common import D


def chain(tag):
    out = D / (tag + "_chain")
    out.mkdir(exist_ok=True)
    poses = {}
    for path in sorted((D / tag).glob("*.npz")):
        with np.load(path) as a:
            ids = a["ids"]
            T = a["T"].astype(float)
        overlap = [k for k, i in enumerate(ids) if i in poses]
        if overlap:
            target = np.array([poses[ids[k]] for k in overlap])
            # Вращение из ориентаций устойчиво для почти коллинеарных центров.
            u, _, v = np.linalg.svd(
                (target[:, :3, :3] @ T[overlap, :3, :3].transpose(0, 2, 1)).sum(0)
            )
            r = u @ v
            prev = target[:, :3, 3]
            xyz = T[:, :3, 3] @ r.T
            scale = (
                1
                if tag == "pix"
                else np.median(
                    np.linalg.norm(np.diff(prev, axis=0), axis=1)
                    / np.maximum(
                        np.linalg.norm(np.diff(xyz[overlap], axis=0), axis=1), 1e-8
                    )
                )
            )
            T[:, :3, 3] = scale * xyz + (prev - scale * xyz[overlap]).mean(0)
            T[:, :3, :3] = r @ T[:, :3, :3]
        for i, t in zip(ids, T):
            if i not in poses:
                poses[i] = t
    np.savez(
        out / "sparse.npz",
        ids=list(poses),
        T=np.array(list(poses.values()))[:, :3],
        valid=np.ones(len(poses), bool),
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        chain(tag)
