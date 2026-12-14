"""Изолированное восстановление мировых координат только для проверки ответов."""

import itertools

import numpy as np
from scipy.spatial import cKDTree
from visual import ROOT, rotation


def truth(name):
    name = name.removesuffix("_12")
    if name.startswith("ood"):
        return None
    data = np.load(
        ROOT
        / "eval"
        / ({"stress": "test", "noisy": "dev", "aug": "train"}.get(name, name) + ".npz")
    )
    return data["poses"]


class Audit:
    def __init__(self, name, h, lengths):
        self.map = np.load(ROOT / "eval/world.npz")["poses"][::6]
        self.xyz = self.map[:, :3]
        r = np.stack([rotation(p) for p in self.map[:, 3]])
        ids = h[:, 0].astype(int)
        self.pos = self.xyz[ids] + np.einsum("bij,bj->bi", r[ids], h[:, 3:6])
        self.rows = np.repeat(np.arange(len(lengths)), lengths)
        self.q = truth(name)
        self.lengths = lengths
        if self.q is None:
            self.err = np.full(len(h), np.inf)
            self.label = np.full(len(lengths), -1)
        else:
            assert len(self.q) == len(lengths)
            self.err = np.linalg.norm(self.pos - self.q[self.rows, :3], axis=1)
            self.label = cKDTree(self.xyz).query(self.q[:, :3])[1]
        self.y = np.select([self.err <= 0.5, self.err <= 2], [1, -1], default=-10)

    def oracle(self, keep):
        best = np.full(len(self.lengths), np.inf)
        np.minimum.at(best, self.rows[keep], self.err[keep])
        return [(best <= 0.5).sum(), (best > 2).sum(), np.isinf(best).sum()]


def report(name):
    a = np.load(ROOT / (name + ".npz"))
    h = a["h"]
    audit = Audit(name, h, a["lengths"])
    base = h[:, 2] == 0
    print(
        name,
        len(h),
        audit.oracle(base),
        audit.oracle(~base),
        audit.oracle(h[:, 0] >= 0),
    )
    start = np.r_[0, np.cumsum(a["lengths"])]
    for key in [8, 18, 20]:
        for mask in [base, ~base, h[:, 0] >= 0]:
            ids = [
                j
                for l, r in itertools.pairwise(start)
                if len(use := np.flatnonzero(mask[l:r]) + l)
                for j in [use[np.argmax(h[use, key])]]
            ]
            e = audit.err[ids]
            print(key, len(e), (e <= 0.5).sum(), (e > 2).sum(), audit.y[ids].sum())


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:]:
        report(s)
