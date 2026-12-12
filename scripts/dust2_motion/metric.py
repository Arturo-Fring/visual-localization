"""Масштаб нейросети и проверка чистой цепочки Pi3X без SfM."""

import numpy as np
from common import D, K, key


def metric():
    data = dict(np.load(D / "loops/sparse.npz"))
    scale = float(np.median(np.load(D / "pix_layer/scale.npz")["scales"]))
    data["xyz"] *= scale
    data["T"][:, :, 3] *= scale
    folder = D / "prior"
    folder.mkdir(exist_ok=True)
    np.savez(folder / "sparse.npz", **data)
    chain = dict(np.load(D / "pix_chain/sparse.npz"))
    segments = []
    for f in sorted((D / "pix").glob("*.npz")):
        with np.load(f) as a:
            for n, i in enumerate(a["ids"]):
                if i // 8 < len(segments):
                    continue
                j = len(segments)
                assert chain["ids"][j] == i
                p, d = key(i)
                z = a["z"][n].astype("f")
                c = a["conf"][n].astype("f")
                x, y = np.rint((p + 0.5) * 0.7 - 0.5).astype(int).T
                use = np.flatnonzero(c[y, x] > 0.45)[:450]
                T = chain["T"][j]
                xyz = (
                    np.c_[p[use], np.ones(len(use))]
                    @ np.linalg.inv(K).T
                    * z[y[use], x[use], None]
                ) @ T[:, :3].T + T[:, 3]
                segments.append((xyz, d[use], p[use], np.full(len(use), j)))
    xyz, d, p, view = map(np.concatenate, zip(*segments))
    folder = D / "direct"
    folder.mkdir(exist_ok=True)
    np.savez(
        folder / "sparse.npz",
        **chain,
        xyz=xyz,
        d=d,
        uv=p,
        view=view,
        error=np.zeros(len(d)),
        track=np.arange(len(d)),
    )


if __name__ == "__main__":
    metric()
