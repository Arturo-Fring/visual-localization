"""Индекс Relay на неизменных RGB Wheel. Нет доступа к позам и глубине запросов."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from encode import model
from features import local
from pairs import Retrieval, padded
from PIL import Image

ROOT = Path(".lab/survey_lab/joint/wheel")
CACHE = ROOT / "relay"
CACHE.mkdir(exist_ok=True)


def frame(path):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    p, d = local(rgb)
    if path.parent.name == "rgb":
        i = int(path.stem)
        z = (
            np.load(ROOT / "z" / f"{i // 6:06}.npy", mmap_mode="r")[i % 6].astype("f")
            * 0.001
        )
        u, v = np.rint(p).astype(int).T
        depth = z[v, u]
        keep = (
            (depth > 0.25)
            & (depth < 15)
            & ((cv2.dilate(z, None) - cv2.erode(z, None))[v, u] < 0.08 * depth)
        )
        ids = np.flatnonzero(keep)[:400]
        return rgb, {"p": p[ids], "d": d[ids].astype("e"), "z": depth[ids]}
    return rgb, {"p": p, "d": d.astype("e")}


@torch.inference_mode()
def encode():
    net = model(False)
    start = time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for folder in ("rgb", "query"):
            files = sorted((ROOT / folder).glob("*.png"))
            for i in range(0, len(files), 32):
                dest = CACHE / f"{folder}-{i:05}.npz"
                if dest.exists():
                    continue
                batch = list(pool.map(frame, files[i : i + 32]))
                tensor = torch.stack(
                    [net.transform(Image.fromarray(im)) for im, _ in batch]
                ).cuda()
                vec = net.model.aggregation(net.model.backbone(tensor)).cpu().numpy()
                data = {
                    key: np.concatenate([a[key] for _, a in batch])
                    for key in batch[0][1]
                }
                np.savez(
                    CACHE / "batch.npz",
                    vec=vec,
                    counts=[len(a["p"]) for _, a in batch],
                    **data,
                )
                (CACHE / "batch.npz").replace(dest)
                if i % 1024 == 0:
                    print(folder, i, round(time.monotonic() - start), flush=True)


def batches(folder):
    for path in sorted(CACHE.glob(folder + "-?????.npz")):
        with np.load(path) as a:
            yield dict(a)


def pad(a, n):
    return np.stack(
        [padded(d, n) for d in np.split(a["d"], np.cumsum(a["counts"])[:-1])]
    )


@torch.inference_mode()
def match():
    engine = Retrieval.__new__(Retrieval)
    engine.vec = torch.empty((7026, 512), device="cuda")
    engine.desc = torch.empty((7026, 400, 128), dtype=torch.float16, device="cuda")
    for i, a in enumerate(batches("rgb")):
        engine.vec[i * 32 : (i + 1) * 32] = torch.from_numpy(a["vec"])
        engine.desc[i * 32 : (i + 1) * 32] = torch.from_numpy(pad(a, 400))
    parts = []
    for a in batches("query"):
        vec = torch.from_numpy(a["vec"]).cuda()
        desc = torch.from_numpy(pad(a, 648)).cuda()
        for i in range(0, len(vec), 8):
            out = engine.match(vec[i : i + 8], desc[i : i + 8])
            parts.append({k: v.cpu().numpy() for k, v in out.items()})
    np.savez(
        CACHE / "pairs.npz",
        **{k: np.concatenate([b[k] for b in parts]) for k in parts[0]},
    )


@torch.inference_mode()
def exhaustive():
    """Точный глобальный поиск Anchor и ROOM по одному набору дескрипторов."""
    from locator import Locator

    src = np.load(CACHE / "points.npz")
    use = np.flatnonzero(src["xyz"][:, 2] > -0.2)
    d = np.concatenate([a["d"] for a in batches("rgb")])
    assert len(d) == len(src["xyz"])
    samples = []
    for j, a in enumerate(batches("query")):
        for i, desc in enumerate(np.split(a["d"], np.cumsum(a["counts"])[:-1])):
            if (32 * j + i) % 10 == 0:
                samples.append(desc)
    for name, ids in [("room", None), ("anchor", use)]:
        engine = Locator.__new__(Locator)
        engine.bank = torch.tensor(
            d if ids is None else d[ids], device="cuda"
        ).T.contiguous()
        tick = time.monotonic()
        result = []
        for i, desc in enumerate(samples):
            ix, ratio = engine.match(desc)
            result.append((ix if ids is None else ids[ix], ratio))
            if i % 100 == 0:
                print(name, i, round(time.monotonic() - tick), flush=True)
        a, b = zip(*result, strict=True)
        np.savez(
            CACHE / (name + ".npz"),
            ix=np.concatenate(a),
            ratio=np.concatenate(b),
            off=np.r_[0, np.cumsum(list(map(len, a)))],
        )
        del engine


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if "exhaustive" in sys.argv:
        exhaustive()
        sys.exit()
    if "match" not in sys.argv:
        encode()
    match()
