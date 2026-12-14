"""Два банка одной выдачи для Office и Replica, отдельный банк для Court."""

import itertools
import sys

import cv2
import numpy as np
import torch
from encode import model
from encode import run as extract
from pairs import Retrieval, padded, run
from PIL import Image
from room_index import rgb_list
from visual import ROOT


@torch.inference_mode()
def prepare(net, key):
    paths = rgb_list(key)
    vec = []
    for i in range(0, len(paths), 32):
        x = torch.stack(
            [net.transform(Image.open(f).convert("RGB")) for f in paths[i : i + 32]]
        ).cuda()
        vec.append(net.model.aggregation(net.model.backbone(x)))
    r = Retrieval.__new__(Retrieval)
    r.vec = torch.vstack(vec)
    off = np.load(ROOT / f"room_{key}.npz")["off"]
    d = np.load(ROOT / f"room_{key}_desc.npy")
    r.desc = torch.tensor(
        np.stack([padded(d[l:j], 400) for l, j in itertools.pairwise(off)]),
        device="cuda",
    )
    assert len(r.desc) == len(r.vec)
    np.save(ROOT / f"room_{key}_vec.npy", r.vec.cpu().numpy())
    return r


if __name__ == "__main__":
    cv2.setNumThreads(1)
    net = model()
    for k in sys.argv[1:]:
        r = prepare(net, k)
        for tag in (
            ["room-court"] if k == "court" else ["room-office", "room-apartment_0"]
        ):
            extract(net, tag)
            run(r, tag)
