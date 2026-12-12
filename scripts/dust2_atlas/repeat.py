"""Контроль устойчивости инкрементального SfM при том же графе соответствий."""

import shutil
import sys

import export
import map_sfm
import numpy as np
from common import D
from fusion import combined
from prune import keep, save


def run(tag, seed):
    source = D / tag
    run = f"{tag}_{seed}"
    path = D / run
    path.mkdir(exist_ok=True)
    if not (path / "sparse.npz").exists():
        for name in ["matches.npz", "pairs.db", "verified"]:
            if not (path / name).exists():
                shutil.copyfile(source / name, path / name)
        if tag == "fused":
            export.key = combined
        map_sfm.reconstruct(run, seed=seed)
        export.extract(run)
    a = dict(np.load(path / "sparse.npz"))
    if tag == "fused":
        mask = a["d"][:, -1] == 0
        a = {k: v if k in ["ids", "T", "valid"] else v[mask] for k, v in a.items()}
        a["d"] = a["d"][:, :128]
        save(a, keep(a), f"clean_{seed}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
