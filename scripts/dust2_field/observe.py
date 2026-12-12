"""Измерения по новым RGB. Поиск не загружает контрольные координаты."""

import json
import sys

import cv2
import numpy as np
import torch
from cache_guard import digest, numbered
from common import name
from features import local
from field_data import H, N, P
from lab_bookstore_vpr import CHECKPOINTS, HUB, salad_model
from locate import CameraMap


def query_features(i):
    path = P / "probes" / name(i)
    dest = P / "keys" / f"{i:05}.npz"
    signature = digest(path)
    if dest.exists():
        with np.load(dest) as f:
            if str(f["key"]) == signature:
                return f["p"], f["d"]
    p, d = local(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
    np.savez(dest, p=p, d=d, key=signature)
    return p, d


@torch.inference_mode()
def encode(files):
    net = (
        salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
        .cuda()
        .eval()
    )
    outputs = []
    for i in range(0, len(files), 12):
        batch = np.stack(
            [
                cv2.resize(
                    cv2.imread(str(f))[:, :, ::-1],
                    (336, 252),
                    interpolation=cv2.INTER_AREA,
                )
                for f in files[i : i + 12]
            ]
        )
        x = torch.from_numpy(batch).cuda().float() / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )
        outputs.append(net(x.permute(0, 3, 1, 2)).cpu().numpy())
    return np.concatenate(outputs)


def run():
    files = numbered(P / "probes", N)
    (P / "keys").mkdir(exist_ok=True)
    bank = CameraMap("clean", "safe")
    rows = []
    for i in range(N):
        r = bank.predict(*query_features(i))
        r.pop("support", None)
        rows.append(r)
        if i % 500 == 0:
            print(P, i, flush=True)
    (P / "base.json").write_text(json.dumps(rows))
    print(P, "PnP", len(rows), flush=True)
    if "--salad" in sys.argv:
        x = encode(files)
        np.save(P / "salad.npy", x)
        np.save(P / "similarity.npy", x @ np.load(H / "ref_salad.npy").T)
        print(P, "SALAD", x.shape, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run()
