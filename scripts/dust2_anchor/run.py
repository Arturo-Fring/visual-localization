"""Слепое предсказание по пронумерованным RGB или их кэшу."""

import json
import sys
import time

import cv2
import numpy as np
import torch
from features import OUT, read
from locator import Locator, PlaceLocator, build


def run(layout, splits, tag):
    hybrid = PlaceLocator(layout, tag == "noisy") if tag in ("final", "noisy") else None
    loc = hybrid.main if hybrid else Locator(layout, tag)
    from learned import cached

    ref = np.load(OUT / "survey_eigen.npz")["features"]
    for name in splits:
        k = (
            np.array(loc.m["K"])
            if name != "cross"
            else np.array(
                json.loads(
                    (OUT.parent / "global-survey/sensor/camera.json").read_text()
                )["K"]
            ).reshape(3, 3)
        )
        files = sorted((OUT / name).glob("*.png"))
        scores = np.load(OUT / (name + "_eigen.npz"))["features"] @ ref.T
        assert len(files) == len(scores)
        scores[:, ~loc.use] = -np.inf
        out = []
        start = time.monotonic()
        for i, path in enumerate(files):
            cv2.setRNGSeed(443)
            result = (
                hybrid.replay(path, k)
                if hybrid
                else loc.predict(*(cached if loc.kind == "xfeat" else read)(path), k)
            )
            rank = np.argsort(-scores[i])[: loc.use.sum()]
            result["eigen"] = list(dict.fromkeys(loc.node[rank // 12].tolist()))[:3]
            out.append(result)
            if i % 100 == 0:
                print(name, i, round(time.monotonic() - start, 1), flush=True)
        (OUT / f"{tag}_{layout}_{name}.json").write_text(json.dumps(out))
        print(name, len(files), "answers", sum(p["node"] >= 0 for p in out), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1] == "build":
        build(*sys.argv[2:])
    else:
        for layout in sys.argv[2].split(","):
            run(layout, sys.argv[3:], sys.argv[1])
