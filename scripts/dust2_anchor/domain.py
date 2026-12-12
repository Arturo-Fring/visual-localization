"""Диагностика переноса между рендерерами с SuperPoint из LightGlue."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from features import OUT, sha256
from locator import Locator, build
from transfer import clean


def setup():
    os.environ["TORCH_HOME"] = str(Path(".lab/cache/torch").resolve())
    sys.path.insert(0, ".lab/sources/LightGlue")
    sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
    from lightglue import SuperPoint

    return SuperPoint(max_num_keypoints=640, detection_threshold=0.002).eval().cuda()


@torch.inference_mode()
def extract(img):
    data = torch.from_numpy(img.copy()).float().cuda().permute(2, 0, 1) / 255.0
    out = net.extract(data, resize=None)
    return tuple(out[k][0].cpu().numpy() for k in ("keypoints", "descriptors"))


def cached(f):
    path = OUT / "sp" / (sha256(f) + ".npz")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        p, d = extract(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
        np.savez(path, p=p, d=d)
        return p, d
    with np.load(path) as a:
        return a["p"], a["d"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    net = setup()
    if not (OUT / "sp_landmarks.npz").exists():
        build("sp", cached)
    k = np.array(
        json.loads((OUT.parent / "global-survey/sensor/camera.json").read_text())["K"]
    ).reshape(3, 3)
    loc = Locator("full", "v1", kind="sp")
    for mode in ["raw", "clean", "blur"]:
        predictions = []
        for path in sorted((OUT / "cross").glob("*.png")):
            img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            if mode == "clean":
                img = clean(img)
            if mode == "blur":
                img = cv2.GaussianBlur(img, (5, 5), 1.1)
            cv2.setRNGSeed(443)
            predictions.append(loc.predict(*extract(img), k))
        (OUT / f"sp{mode}_full_cross.json").write_text(json.dumps(predictions))
        print(mode, len(predictions), sum(p["n"] > 0 for p in predictions))
