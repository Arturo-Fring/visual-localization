"""Дескрипторы для покадровой и вероятностной локализации. Нет доступа к разметке."""

import json
import sys

import cv2
import features
import lab_bookstore_vpr
import numpy as np
import torch
from cache_guard import Artifact, numbered, signature
from common import D, name
from features import local
from frame import H
from lab_bookstore_vpr import CHECKPOINTS, HUB, salad_model
from locate import CameraMap


def frames(folder, ids):
    for i in ids:
        im = cv2.imread(str(folder / name(i)))
        if im is None:
            raise FileNotFoundError(folder / name(i))
        yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def encode(tasks):
    net = None
    weight = CHECKPOINTS / "dino_salad.ckpt"
    source = HUB / "serizba_salad_main"
    version = signature(
        [
            __file__,
            lab_bookstore_vpr.__file__,
            weight,
            source / "models/aggregators/salad.py",
            source / "models/backbones/dinov2.py",
        ],
        cv2.__version__,
        torch.__version__,
    )
    for tag in tasks:
        f = H / f"{tag}_salad.npy"
        if tag == "ref":
            u = np.load(D / "clean/sparse.npz")
            ids = u["ids"][u["valid"]]
            folder = D / "rgb"
        else:
            folder = H / tag
            if tag in ("shots", "sight"):
                with np.load(H / f"{tag}.npz") as plan:
                    count = len(plan["ids"])
            else:
                count = {"passes": 1200, "offset": 600}[tag]
            numbered(folder, count)
            ids = np.arange(count)
        cache = Artifact(
            f, signature((folder / name(i) for i in ids), version, ids.tolist())
        )
        if cache.current():
            continue
        if net is None:
            net = salad_model(source, weight).cuda().eval()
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
        cache.commit()
        print(D.name, tag, result.shape, flush=True)


def pnp(offset=False, reserve=False):
    bank = CameraMap("clean", "safe")
    tag = "reserve" if reserve else "offset" if offset else "passes"
    prefix = "" if tag == "passes" else tag + "_"
    path = H / (prefix + "cache")
    path.mkdir(exist_ok=True)
    records = []
    version = signature([features.__file__], cv2.__version__, np.__version__)
    for i, image in enumerate(
        numbered(H / tag, {"passes": 1200, "offset": 600, "reserve": 900}[tag])
    ):
        f = path / f"{i:05}.npz"
        cache = Artifact(f, signature([image], version))
        if cache.current():
            with np.load(f) as a:
                p, d = a["p"], a["d"]
        else:
            p, d = local(next(frames(H / tag, [i])))
            np.savez(f, p=p, d=d)
            cache.commit()
        r = bank.predict(p, d)
        r.pop("support", None)
        records.append(r)
    (H / (prefix + "pnp.json")).write_text(json.dumps(records))
    print(D.name, "processed", len(records), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if sys.argv[1] == "pnp":
        pnp("--offset" in sys.argv, "--reserve" in sys.argv)
    else:
        encode(sys.argv[1:])
