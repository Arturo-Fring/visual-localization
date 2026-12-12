"""Контроль на авторских признаках XFeat. Входом остаётся RGB."""

import sys
from functools import lru_cache

import cv2
import numpy as np
import torch
from features import OUT, sha256


@lru_cache
def network():
    source = OUT.parents[1] / "sources/XFeat"
    sys.path.insert(0, str(source))
    from modules.xfeat import XFeat

    weights = source / "weights/xfeat.pt"
    print("XFeat", sha256(weights), file=sys.stderr)
    return XFeat(
        weights=torch.load(weights, map_location="cpu", weights_only=True), top_k=640
    )


def learned(rgb):
    feat = network().detectAndCompute(rgb)[0]
    return tuple(feat[k].cpu().numpy() for k in ("keypoints", "descriptors"))


def cached(path):
    dst = OUT / "xfeat" / (sha256(path) + ".npz")
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        p, d = learned(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        np.savez(dst, p=p, d=d)
        return p, d
    with np.load(dst) as data:
        return data["p"], data["d"]
