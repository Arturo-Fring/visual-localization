"""Перенос на Cycles: ранжирование по SuperPoint и попарная проверка LightGlue."""

import json
import sys

import cv2
import domain
import numpy as np
import torch
from features import OUT
from locator import Locator


def features(p, d, size):
    return {
        "keypoints": torch.tensor(p, device="cuda")[None],
        "descriptors": torch.as_tensor(d, device="cuda").float()[None],
        "image_size": torch.tensor([size], device="cuda"),
    }


@torch.inference_mode()
def infer(img, loc, match, k):
    p, d = domain.extract(img)
    ix, ratio = loc.match(d)
    score = np.bincount(loc.view[ix], weights=(1 - ratio) ** 2, minlength=864)
    views = np.argsort(-score)[:12]
    query = features(p, d, (320, 240))
    pairs = []
    for v in views:
        idx = np.flatnonzero(loc.view == v)
        ref = features(loc.uv[idx], loc.bank.T[idx], (480, 360))
        out = match({"image0": query, "image1": ref})
        a, b = out["matches"][0].cpu().numpy().T
        pairs.extend(zip(out["scores"][0].cpu().numpy(), a, idx[b]))
    # Объединение по физической окрестности станции. На пиксель один лучший матч.
    best = None
    pairs.sort(reverse=True)
    for v in views:
        st = loc.stations[v // 12]
        near = np.linalg.norm(loc.stations - st, axis=1) < 4.5
        use = {}
        for conf, a, b in pairs:
            if near[loc.view[b] // 12]:
                use.setdefault(a, b)
        if len(use) < 10:
            continue
        sol = loc.fit(p[list(use)], k, np.array(list(use.values())), np.zeros(len(use)))
        if sol and sol["n"] >= 10 and (best is None or sol["n"] > best["n"]):
            best = sol
    return best or {"node": -1, "n": 0}


if __name__ == "__main__":
    torch.set_num_threads(1)
    domain.net = domain.setup()
    from lightglue import LightGlue

    match = LightGlue(features="superpoint", mp=True).eval().cuda()
    k = np.array(
        json.loads((OUT.parent / "global-survey/sensor/camera.json").read_text())["K"]
    ).reshape(3, 3)
    loc = Locator("full", "v1", kind="sp")
    split = sys.argv[1] if len(sys.argv) > 1 else "cross"
    preds = []
    for i, f in enumerate(sorted((OUT / split).glob("*.png"))):
        cv2.setRNGSeed(443)
        preds.append(
            infer(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), loc, match, k)
        )
        if i % 10 == 0:
            print(i, preds[-1]["n"])
    (OUT / f"glue_full_{split}.json").write_text(json.dumps(preds))
