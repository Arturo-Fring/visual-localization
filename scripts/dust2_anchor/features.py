"""Кэш RGB-признаков по хешу содержимого. Не читает позы и глубину."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from uirs.methods.vpr import ResNetGeMEncoder, sha256

OUT = Path(".lab/dust2/anchor")


def local(rgb):
    sift = cv2.SIFT_create(nfeatures=640, contrastThreshold=0.015)
    kp, d = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if not kp:
        return np.empty((0, 2), "f"), np.empty((0, 128), "f")
    return np.array([k.pt for k in kp], "f"), np.sqrt(
        d / np.maximum(d.sum(1, keepdims=True), 1)
    )


def key(f):
    return OUT / "sift" / (sha256(f) + ".npz")


def extract(f):
    path = key(f)
    if not path.exists():
        p, d = local(np.asarray(Image.open(f).convert("RGB")))
        np.savez(path, p=p, d=d)


def read(f):
    with np.load(key(f)) as a:
        return a["p"], a["d"]


def encode(model, split):
    files = sorted((OUT / split).glob("*.png"))
    assert files
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(extract, files))
    sig = hashlib.sha256("".join(map(sha256, files)).encode()).hexdigest()
    path = OUT / (split + "_eigen.npz")
    if not path.exists() or np.load(path)["sig"] != sig:

        def batch(i):
            return model.encode(
                [Image.open(p).convert("RGB") for p in files[i : i + 16]]
            )

        np.savez(
            path,
            sig=sig,
            features=np.vstack([batch(i) for i in range(0, len(files), 16)]),
        )
    print(split, len(files), sig, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    (OUT / "sift").mkdir(exist_ok=True)
    hub = Path.home() / ".cache/torch/hub"
    model = ResNetGeMEncoder(
        hub / "checkpoints/ResNet18_512_eigenplaces.pth",
        hub / "gmberton_eigenplaces_main/eigenplaces_model",
        threads=6,
    )
    (OUT / "model.json").write_text(
        json.dumps(
            {**model.metadata, "numpy": np.__version__, "cv2": cv2.__version__},
            indent=2,
        )
    )
    for split in sys.argv[1:]:
        encode(model, split)
