"""Замороженные карты. От запросов читается только исходный RGB."""

import sys

from base import R, csvfile, cv, load, np, out, points, read, transform
from pairs import XFeat, pack, torch

sys.path.insert(0, "scripts/relay")
from solve import estimate


@torch.inference_mode()
def feature(keys, net):
    u = []
    d = []
    for k in range(0, len(keys), 8):
        batch = []
        for key in keys[k : k + 8]:
            with load(*key) as f:
                batch.append(f["rgb_original"])
        for item in net.detectAndCompute(
            torch.from_numpy(np.stack(batch)).cuda().permute(0, 3, 1, 2).float() / 255,
            top_k=640,
        ):
            u.append(item["keypoints"].cpu().numpy())
            d.append(item["descriptors"].cpu().numpy())
    return u, pack(d, 640)


def run(site, n, net):
    p = out / site
    g = dict(np.load(p / "graph.npz"))
    idx = np.flatnonzero(g["L"] == 0)
    keys = read(p / "keys.json")
    P = np.load(p / "basis.npy") @ g["X"]
    maps = [keys[i] for i in idx]
    uv, bank = feature(maps, net)
    q = [(n, i) for i in range(0, read(out / n / "audit.json")["good"], 8)]
    uq, test = feature(q, net)
    rows = []
    cv.setRNGSeed(42)
    for (name, k), u, x in zip(q, uq, test):
        score = (
            ((x[:160] @ bank[:, :160].transpose(1, 2)).amax(2) - 0.78)
            .clamp(min=0)
            .sum(1)
        )
        top = list(map(int, score.topk(12).indices.cpu().numpy()))
        poses = []
        for rank, j in enumerate(top):
            m = (x @ bank[j].T).float()
            a, b = m.topk(2, dim=1)
            v = b[:, 0]
            ok = (
                (m.argmax(0)[v] == torch.arange(640, device="cuda"))
                & (a[:, 0] > 0.75)
                & (a[:, 0] - a[:, 1] > 0.025)
            )
            h = np.flatnonzero(ok.cpu().numpy())
            if len(h) < 12:
                continue
            with load(*maps[j]) as f:
                xyz = points(uv[j][v[h].cpu().numpy()], cv.medianBlur(f["depth"], 3))
            good = xyz[:, 2] > 0
            ratio = np.sqrt(
                ((1 - a[h, 0]).clamp(min=0) / (1 - a[h, 1]).clamp(min=0.0001))
                .cpu()
                .numpy()
            )
            res = estimate(
                R,
                u[h][good],
                transform(P[idx[j]], xyz[good]),
                ratio[good],
                int(idx[j]),
                rank,
                float(score[j]),
                0,
                np.full(good.sum(), idx[j]),
            )
            if res is None:
                continue
            row, rot, ix = res
            if len(ix) >= 12 and row[14] * 480 * 360 / 307200 >= 0.02:
                poses.append((len(ix), int(idx[j]), row[3:6], rot))
        poses.sort(key=lambda t: -t[0])
        votes = [
            (i, j)
            for i, (_, a, c, r) in enumerate(poses)
            for j, (_, b, d, s) in enumerate(poses)
            if j > i
            and abs(a - b) >= 5
            and np.linalg.norm(c - d) < 0.25
            and np.trace(r @ s.T) > 1 + 2 * np.cos(np.deg2rad(10))
        ]
        best = poses[votes[0][0]] if votes else None
        rows.append(
            {
                "frame": k,
                "candidates": len(poses),
                "consensus": len(votes),
                "anchor": best[1] if best else None,
                "xyz": best[2].tolist() if best else None,
                "rot": best[3].tolist() if best else None,
            }
        )
    csvfile(p / "query.csv", rows)
    print(
        site,
        n,
        len(rows),
        sum(r["candidates"] > 0 for r in rows),
        sum(r["consensus"] > 0 for r in rows),
    )


torch.manual_seed(42)
net = XFeat()
run("lab1", "query_01", net)
run("lab2", "stereo_query", net)
