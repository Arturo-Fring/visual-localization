"""Дескрипторы для покадровой и вероятностной локализации. Нет доступа к разметке."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from common import D, name
from features import local
from lab_bookstore_vpr import CHECKPOINTS, HUB, salad_model
from locate import CameraMap

H = Path(".lab/dust2/topology") / D.name


def frames(folder, ids):
    for i in ids:
        im = cv2.imread(str(folder / name(i)))
        if im is None:
            raise FileNotFoundError(folder / name(i))
        yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def encode(tasks):
    net = (
        salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
        .cuda()
        .eval()
    )
    for tag in tasks:
        f = H / f"{tag}_salad.npy"
        if f.exists():
            continue
        if tag == "ref":
            u = np.load(D / "clean/sparse.npz")
            ids = u["ids"][u["valid"]]
            folder = D / "rgb"
        else:
            folder = H / tag
            ids = np.arange(len(list(folder.glob("*.png"))))
        if tag == "passes":
            assert len(ids) == 1200
        out = []
        for start in range(0, len(ids), 12):
            images = np.stack(
                [
                    cv2.resize(x, (336, 252), interpolation=cv2.INTER_AREA)
                    for x in frames(folder, ids[start : start + 12])
                ]
            )
            b = torch.from_numpy(images).cuda().float() / 255.0
            b = (b - b.new_tensor([0.485, 0.456, 0.406])) / b.new_tensor(
                [0.229, 0.224, 0.225]
            )
            out.append(net(b.permute(0, 3, 1, 2)).cpu().numpy())
        result = np.vstack(out)
        assert np.isfinite(result).all()
        np.save(f, result)
        print(D.name, tag, result.shape, flush=True)


def pnp(offset=False, reserve=False):
    bank = CameraMap("clean", "safe")
    path = H / ("reserve_cache" if reserve else "offset_cache" if offset else "cache")
    path.mkdir(exist_ok=True)
    records = []
    for i in range(900 if reserve else 600 if offset else 1200):
        f = path / f"{i:05}.npz"
        if f.exists():
            with np.load(f) as a:
                p, d = a["p"], a["d"]
        else:
            p, d = local(
                next(
                    frames(
                        H
                        / ("reserve" if reserve else "offset" if offset else "passes"),
                        [i],
                    )
                )
            )
            np.savez(f, p=p, d=d)
        r = bank.predict(p, d)
        r.pop("support", None)
        records.append(r)
    (
        H
        / (
            "reserve_pnp.json"
            if reserve
            else "offset_pnp.json"
            if offset
            else "pnp.json"
        )
    ).write_text(json.dumps(records))
    print(D.name, "processed", len(records), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if sys.argv[1] == "pnp":
        pnp("--offset" in sys.argv, "--reserve" in sys.argv)
    else:
        encode(sys.argv[1:])
