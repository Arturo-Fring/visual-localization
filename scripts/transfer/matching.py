"""Общий поиск локальных соответствий. Кадр всегда ищется в обеих картах."""

import sys
import time

import numpy as np
import torch
from cache_guard import signature
from measure import Bank
from workspace import KNOWN, MODES, ROOT, sites


def banks(root, site, modes):
    return [
        root / "atlas" / site / "clean/sparse.npz",
        *[root / "field" / site / f"new_{m}_1.npz" for m in modes],
    ]


def hloc_model(path):
    sys.path.insert(0, str(ROOT / "hloc"))
    from hloc.matchers.nearest_neighbor import NearestNeighbor

    data = np.load(path)
    views = data["view"]
    obs = [np.flatnonzero(views == i) for i in np.flatnonzero(data["valid"])]
    n = max(map(len, obs))
    padded = np.full((len(obs), n), -1)
    for i, ix in enumerate(obs):
        padded[i, : len(ix)] = ix
    bank = np.vstack([data["d"], np.zeros((1, 128), "f")])
    bank = torch.tensor(bank, device="cuda")
    descriptor = bank[torch.tensor(padded, device="cuda")].transpose(1, 2).contiguous()
    net = NearestNeighbor({"ratio_threshold": 0.82}).cuda().eval()

    def match(d, top):
        if not len(d):
            return np.empty((0, 3), "i4")
        q = torch.tensor(d, device="cuda").T.unsqueeze(0)
        sel = descriptor[torch.tensor(top, device="cuda")]
        idx = (
            net({"descriptors0": q.expand(len(top), -1, -1), "descriptors1": sel})[
                "matches0"
            ]
            .cpu()
            .numpy()
        )
        a, b = np.nonzero(idx >= 0)
        k = padded[top[a], idx[a, b]]
        good = k >= 0
        return np.c_[top[a], b, k][good].astype("i4")

    return match


@torch.inference_mode()
def run(version, splits):
    root = ROOT / version
    paths = [banks(root, s, MODES) for s in KNOWN]
    key = signature([p for group in paths for p in group], "transfer-match-v1")
    refs = [np.load(root / "topology" / s / "ref_salad.npy") for s in KNOWN]
    hloc = [hloc_model(group[0]) for group in paths]
    models = [Bank(f) for group in paths for f in group]
    for split in splits:
        for site in sites(split):
            t = time.perf_counter()
            dest = root / split / site
            dest.mkdir(exist_ok=True, parents=True)
            query = ROOT / split / site
            features = np.load(query / "appearance.npz")
            vectors = features["vec"]
            sims = [vectors @ r.T for r in refs]
            sig = key + str(features["sig"])
            np.save(dest / "sim.npy", np.hstack(sims))
            top = [np.argsort(-s, axis=1)[:, :10] for s in sims]
            for i in range(len(vectors)):
                file = dest / f"{i:05}.npz"
                if file.exists() and str(np.load(file)["sig"]) == sig:
                    continue
                with np.load(query / "keys" / file.name) as f:
                    p, d = f["p"], f["d"]
                start = time.perf_counter()
                matches = [b.match(d) for b in models]
                mid = time.perf_counter()
                pairs = [f(d, views[i]) for f, views in zip(hloc, top, strict=True)]
                ms = [(mid - start) * 1000, (time.perf_counter() - mid) * 1000]
                np.savez(
                    dest / "next.npz",
                    p=p,
                    ix=np.array([v[0] for v in matches], "i4"),
                    ratio=np.array([v[1] for v in matches]),
                    pair0=pairs[0],
                    pair1=pairs[1],
                    ms=ms,
                    sig=sig,
                )
                (dest / "next.npz").replace(file)
                if i % 400 == 0:
                    print(split, site, i, round(time.perf_counter() - t, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1], sys.argv[2:])
