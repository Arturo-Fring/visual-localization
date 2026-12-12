"""Два банка одной SfM. Поддержка второй модальностью при слабо обусловленном PnP."""

import json
import sys
import time

import cv2
import numpy as np
import torch
from common import D, key, rgb
from learned import learned
from locate import CameraMap


def xfeature(folder, i):
    cache = D / (folder + "_xkeys")
    cache.mkdir(exist_ok=True)
    f = cache / f"{i:05}.npz"
    if not f.exists():
        p, d = learned(rgb(i, folder))
        np.savez(f, p=p, d=d)
        return p, d
    with np.load(f) as a:
        return a["p"], a["d"]


def choose(a, b, unit):
    if not a["n"]:
        return b
    if not b["n"]:
        return a
    d = np.linalg.norm(np.array(a["center"]) - b["center"]) / unit
    if d > 0.035 and max(a["n"], b["n"]) < 25:
        return {"n": 0}
    return b if b["n"] > 2 * a["n"] and a["n"] < 20 else a


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    first, second, tag = sys.argv[1:]
    out = D / tag
    out.mkdir(exist_ok=True)
    f = out / "sparse.npz"
    if not f.exists():
        f.symlink_to("../" + first + "/sparse.npz")
    for split in ["queries", "stress"]:
        for name, fn in [(first, key), (second, xfeature)]:
            path = D / name / f"{split}.json"
            if path.exists():
                continue
            bank = CameraMap(name, "safe")
            answers = []
            t = time.perf_counter()
            for i, p in enumerate(sorted((D / split).glob("*.png"))):
                assert int(p.stem) == i
                result = bank.predict(*(fn(i, split) if fn == key else fn(split, i)))
                result.pop("support", None)
                answers.append(result)
            path.write_text(json.dumps(answers))
            print(name, split, len(answers), time.perf_counter() - t, flush=True)
            del bank
        a, b = [
            json.loads((D / t / f"{split}.json").read_text()) for t in (first, second)
        ]
        data = np.load(f)
        span = np.linalg.norm(np.ptp(data["T"][data["valid"], :, 3], axis=0))
        (out / f"{split}.json").write_text(
            json.dumps([choose(r, s, span) for r, s in zip(a, b, strict=True)])
        )
