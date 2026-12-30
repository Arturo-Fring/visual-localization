"""Дальние связи по EigenPlaces и локальным признакам, повторная проверка разрывов."""

import edges
import torch
from base import E, np, out, read, save
from dense import Einv, grid, icp
from metrics import depth, score
from rescue import differences
from windows import root, sites


@torch.inference_mode()
def run(site):
    p = root / site
    keys = edges.keys = read(out / site / "keys.json")
    assert all("query" not in n for n, i in keys)
    g = dict(np.load(p / "dense.npz"))
    L = g["L"]
    X = g["X"]
    used = set(map(tuple, np.load(out / site / "matches.npz")["pairs"]))
    data = []
    for i in range(len(keys)):
        with np.load(p / "features" / f"{i}.npz") as f:
            data.append(dict(f))
    vec = np.stack([a["vec"] for a in data])
    sim = vec @ vec.T
    proposals = set()
    for i, ids in enumerate(np.argsort(-sim, 1)):
        keep = []
        for j in ids:
            pair = tuple(sorted((i, j)))
            if abs(j - i) < 12 or pair in used or any(abs(j - k) < 6 for k in keep):
                continue
            proposals.add(pair)
            keep.append(j)
            if len(keep) == 4:
                break
        for j in range(i + 1, min(len(keys), i + 9)):
            if L[i] != L[j] and keys[i][0] == keys[j][0]:
                proposals.add((i, j))
    pairs = np.array(sorted(proposals))
    print(site, len(pairs))

    def flatten(key):
        return np.vstack([np.vstack([a[t + key] for t in "sx"]) for a in data])

    M = edges.M = {
        "pairs": pairs,
        "uv": ((flatten("") + 0.5) / 0.75 - 0.5).astype("f"),
        "xyz": flatten("3"),
        "off": np.cumsum([0] + [len(a["s"]) + len(a["x"]) for a in data]),
    }
    mm = []
    for t in "sx":
        desc = torch.zeros(
            (len(data), 512, data[0][t + "d"].shape[1]),
            device="cuda",
            dtype=torch.float16,
        )
        shifts = np.zeros(len(data), int)
        for i, a in enumerate(data):
            d = a[t + "d"][:512]
            desc[i, : len(d)] = torch.as_tensor(d, device="cuda")
            if t == "x":
                shifts[i] = len(a["s"])
        part = []
        for start in range(0, len(pairs), 24):
            i, j = pairs[start : start + 24].T
            s = desc[i] @ desc[j].transpose(1, 2)
            v, idx = s.topk(2, dim=2)
            ok = (
                (v[:, :, 0] > 0.56)
                & (1 - v[:, :, 0] < 0.86**2 * (1 - v[:, :, 1]))
                & (
                    s.argmax(1).gather(1, idx[:, :, 0])
                    == torch.arange(512, device="cuda")
                )
            )
            a, b = torch.where(ok)
            c = idx[a, b, 0]
            a, b, c = torch.stack([a, b, c]).cpu().numpy()
            for k in range(len(i)):
                part.append(
                    np.stack([b[a == k] + shifts[i[k]], c[a == k] + shifts[j[k]]], 1)
                )
        mm.append(part)
        del desc
    M["ns"] = list(map(len, mm[0]))
    M["ij"] = np.vstack([np.vstack(x) for x in zip(*mm)])
    M["mo"] = np.cumsum([0] + [len(s) + len(x) for s, x in zip(*mm)])
    rows = []
    data.clear()
    for k, (i, j) in enumerate(pairs):
        row, A, _ = edges.fit(k)
        if not row["ok"]:
            continue
        t, q, ok = icp(grid(*keys[i]), grid(*keys[j]), A)
        a = score(depth(*keys[j]), depth(*keys[i]), Einv @ t @ E)
        b = score(depth(*keys[i]), depth(*keys[j]), Einv @ np.linalg.inv(t) @ E)
        dt, dr = differences(np.linalg.inv(X[i]) @ X[j], t)
        close = L[i] == L[j]
        good = bool(
            ok
            and min(a[0], b[0]) >= 550
            and max(a[1], b[1]) < 0.045
            and (
                (close and dt < 0.2 and dr < 0.14)
                or (not close and row["good"] >= 25 and q > 0.3)
            )
        )
        rows.append(
            {
                "i": i,
                "j": j,
                "kind": "loop",
                "weight": 0.8,
                "T": t,
                "ok": good,
                "quality": q,
                "med": a[1],
                "n": row["good"],
                "same": close,
                "dt": dt,
                "dr": dr,
            }
        )
    print(
        site,
        "fit",
        len(rows),
        "accepted",
        sum(r["ok"] for r in rows),
        "joins",
        sum(r["ok"] and not r["same"] for r in rows),
    )
    done = {(r["i"], r["j"]) for r in rows if r["ok"]}
    for r in read(p / "neural.json"):
        ij = r["i"], r["j"]
        if r["ok"] and ij not in done:
            rows.append(r)
            done.add(ij)
    print("total", len(done))
    save(p / "extra.json", rows)


if __name__ == "__main__":
    for site in sites:
        run(site)
