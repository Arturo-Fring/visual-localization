"""Исключение коротких фрагментов между пространственными разрывами."""

import numpy as np
from common import D


def keep(data):
    ids = data["ids"]
    step = (
        np.linalg.norm(np.diff(data["T"][:, :, 3], axis=0), axis=1) * 8 / np.diff(ids)
    )
    jumps = (
        (step > np.median(step) * 1.6)
        | (step < np.median(step) * 0.42)
        | (np.diff(ids) > 16)
    )
    groups = np.cumsum(np.r_[0, jumps])
    return (np.bincount(groups)[groups] >= 10) & data["valid"]


def save(data, valid, tag):
    folder = D / tag
    folder.mkdir(exist_ok=True)
    mask = valid[data["view"]]
    out = {k: v if k in ["ids", "T", "valid"] else v[mask] for k, v in data.items()}
    out["valid"] = valid
    np.savez(folder / "sparse.npz", **out)
    print(tag, valid.sum(), mask.sum())


if __name__ == "__main__":
    for src, dst in [("loops", "rootclean"), ("fused", "clean"), ("xbank", "clearnet")]:
        a = dict(np.load(D / src / "sparse.npz"))
        save(a, keep(a), dst)
