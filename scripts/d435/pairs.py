"""Поиск соседних, дальних и межпроходных пар в рамках одного помещения."""

import functools
import operator
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from base import csv, cv, groups, load, np, out, points, save
from features import local
from modules.xfeat import XFeat


def extract(key):
    n, i = key
    with load(n, i) as f:
        im = f["rgb_original"]
        z = cv.medianBlur(f["depth"], 3)
    uv, desc = local(im)
    return im, z, uv, desc


def select(n, step):
    rows = list(csv.DictReader((out / n / "frames.csv").open()))
    ids = []
    for j in range(0, len(rows), step):
        block = [
            r
            for r in rows[j : j + step]
            if abs(float(r["rgb_original_ms"]) - float(r["depth_ms"])) < 10
        ]
        if block:
            ids.append((n, int(max(block, key=lambda r: float(r["lap"]))["i"])))
    return ids


def pack(desc, size):
    a = np.zeros((len(desc), size, desc[0].shape[-1]), "f")
    for i, x in enumerate(desc):
        a[i, : min(size, len(x))] = x[:size]
    return torch.tensor(a, device="cuda", dtype=torch.float16)


def retrieval(x):
    scores = []
    for i in range(len(x)):
        s = (x[i] @ x.transpose(1, 2)).amax(2)
        scores.append(((s - 0.78).clamp(min=0)).sum(1))
    return torch.stack(scores).float().cpu().numpy()


def matches(x, pairs, kind):
    result = []
    for start in range(0, len(pairs), 64):
        i, j = np.array(pairs[start : start + 64]).T
        s = x[i] @ x[j].transpose(1, 2)
        val, ix = s.topk(2, dim=-1)
        same = s.argmax(1).gather(1, ix[:, :, 0]) == torch.arange(
            x.shape[1], device="cuda"
        )
        test = (
            ((1 - val[:, :, 0]) < 0.8**2 * (1 - val[:, :, 1]))
            if kind == "sift"
            else ((val[:, :, 0] > 0.75) & (val[:, :, 0] - val[:, :, 1] > 0.025))
        )
        m = torch.where(same & test, ix[:, :, 0], -1).cpu().numpy()
        for a in m:
            ids = np.flatnonzero(a >= 0)
            result.append(np.column_stack([ids, a[ids]]))
    return result


@torch.inference_mode()
def run(site, net):
    p = out / site
    p.mkdir(exist_ok=True)
    keys = functools.reduce(
        operator.iadd, [select(n, 3 if site != "head" else 1) for n in groups[site]], []
    )
    save(p / "keys.json", keys)
    uvs = []
    pts = []
    sifts = []
    xfeats = []
    with ThreadPoolExecutor(4) as pool:
        for j in range(0, len(keys), 8):
            batch = list(pool.map(extract, keys[j : j + 8]))
            vec = net.detectAndCompute(
                torch.from_numpy(np.stack([v[0] for v in batch]))
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255,
                top_k=640,
            )
            for (_, z, uv, s), v in zip(batch, vec):
                x = v["keypoints"].cpu().numpy()
                a = np.vstack([uv[:640], x])
                uvs.append(a)
                pts.append(points(a, z))
                sifts.append(s[:640])
                xfeats.append(v["descriptors"].cpu().numpy())
    print(site, len(keys), np.median(list(map(len, uvs))))
    scores = retrieval(pack(xfeats, 160))
    np.save(p / "retrieval.npy", scores)
    pairs = set()
    names = np.array([k[0] for k in keys])
    idx = np.arange(len(keys))
    for i, (n, _) in enumerate(keys):
        for j in range(i + 1, min(i + 4, len(keys))):
            if names[j] == n:
                pairs.add((i, j))
        for mask in [(names == n) & (abs(idx - i) > 15), names != n]:
            ix = idx[mask]
            chosen = []
            for j in ix[np.argsort(-scores[i, ix])]:
                if len(chosen) >= 4:
                    break
                if all(abs(j - u) > 6 for u in chosen):
                    pairs.add(tuple(sorted((i, int(j)))))
                    chosen.append(j)
    pairs = sorted(pairs)
    sm = matches(pack(sifts, 640), pairs, "sift")
    xm = matches(pack(xfeats, 640), pairs, "xfeat")
    ij = [
        np.vstack([s, x + [len(sifts[i]), len(sifts[j])]])
        for (i, j), s, x in zip(pairs, sm, xm)
    ]
    np.savez(
        p / "matches.npz",
        pairs=pairs,
        ij=np.vstack(ij).astype("i2"),
        mo=np.cumsum([0] + list(map(len, ij))),
        ns=list(map(len, sm)),
        uv=np.vstack(uvs),
        xyz=np.vstack(pts).astype("f"),
        off=np.cumsum([0] + list(map(len, uvs))),
    )
    print(site, len(pairs), sum(map(len, ij)))


if __name__ == "__main__":
    torch.manual_seed(42)
    net = XFeat()
    for site in sys.argv[1:]:
        run(site, net)
