"""Дополнение RootSIFT обученными взаимными соответствиями XFeat в том же SfM."""

import sys

import cv2
import numpy as np
from common import D, key, rgb


def xkey(i):
    f = D / "xkeys" / f"{i:05}.npz"
    if not f.exists():
        from learned import learned

        p, d = learned(rgb(i))
        np.savez(f, p=p, d=d)
        return p, d
    with np.load(f) as a:
        return a["p"], a["d"]


def combined(i, folder="rgb"):
    p, d = key(i, folder)
    x, v = xkey(i)
    # Тип признака сохранён отдельно, разные пространства не сопоставляются.
    return np.vstack([p, x]), np.r_[
        np.c_[d, np.zeros(len(d), "f")],
        np.c_[np.pad(v, ((0, 0), (0, 64))), np.ones(len(v), "f")],
    ]


def pairs():
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    (D / "xkeys").mkdir(exist_ok=True)
    src = np.load(D / "loops/matches.npz")
    ids = src["ids"]
    offset = np.array([len(key(i)[0]) for i in ids])
    feat = [xkey(i)[1] for i in ids]
    bank = torch.zeros(
        (len(ids), max(map(len, feat)), 64), device="cuda", dtype=torch.float16
    )
    for i, d in enumerate(feat):
        bank[i, : len(d)] = torch.from_numpy(d).cuda()
    pooled = bank.float().mean(1)
    pooled = torch.nn.functional.normalize(pooled - pooled.mean(0), dim=1)
    pairs = {
        (i, j) for i in range(len(ids)) for j in range(i + 1, min(i + 9, len(ids)))
    }
    pairs.update(
        tuple(int(i) // 8 for i in p.split("_")) for p in src.files if p != "ids"
    )
    for i, row in enumerate(np.argsort(-(pooled @ pooled.T).cpu().numpy(), axis=1)):
        for j in [int(v) for v in row if abs(i - v) > 10][:18]:
            pairs.add(tuple(sorted((i, j))))
    out = D / "fused"
    out.mkdir(exist_ok=True)
    matches = {}
    pairs = np.array(sorted(pairs))
    for chunk in np.array_split(pairs, len(pairs) // 32 + 1):
        a, b = chunk.T
        score = bank[a] @ bank[b].transpose(1, 2)
        top, idx = score.max(2)
        mutual = score.argmax(1).gather(1, idx) == torch.arange(
            score.shape[1], device="cuda"
        )
        score.scatter_(2, idx[:, :, None], -1.0)
        ok = (
            (mutual & (top > 0.55) & ((1 - top) < 0.87**2 * (1 - score.amax(2))))
            .cpu()
            .numpy()
        )
        idx = idx.cpu().numpy()
        for k, (i, j) in enumerate(chunk):
            rows = np.flatnonzero(ok[k])
            m = np.c_[rows + offset[i], idx[k, rows] + offset[j]].astype("uint32")
            name = f"{ids[i]}_{ids[j]}"
            if name in src:
                m = np.vstack([src[name], m])
            if len(m) >= 18:
                matches[name] = m
    print(len(ids), len(pairs), len(matches), flush=True)
    np.savez(out / "matches.npz", ids=ids, **matches)


def build():
    import export
    import map_sfm

    map_sfm.key = export.key = combined
    map_sfm.reconstruct("fused")
    export.extract("fused")
    data = dict(np.load(D / "fused/sparse.npz"))
    for tag, feature in [("fused", 0), ("xbank", 1)]:
        out = D / tag
        out.mkdir(exist_ok=True)
        use = data["d"][:, -1] == feature
        bank = {k: v if k in ["ids", "T", "valid"] else v[use] for k, v in data.items()}
        bank["d"] = bank["d"][:, : 64 if feature else 128]
        np.savez(out / "sparse.npz", **bank)
        print(tag, use.sum())


if __name__ == "__main__":
    {"pairs": pairs, "build": build}[sys.argv[1]]()
