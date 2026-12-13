"""Метрическая монокулярная модель UniDepth V2 Small. Только левое RGB и K."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from room_data import inputs, store

sys.path.extend(
    [
        ".lab/sources/UniDepth",
        ".lab/envs/da3-small-cpu/lib/python3.12/site-packages",
        ".lab/envs/unidepth-v2-cpu/lib/python3.12/site-packages",
    ]
)
from uirs.models.unidepth_v2 import load_cpu_model


@torch.inference_mode()
def run(model, site):
    src = inputs("mono", site)
    k = torch.tensor(np.load(src / "K.npy"), dtype=torch.float32)
    files = sorted((src / "rgb").glob("?????.png"))
    begin = time.monotonic()
    count = 0
    for i in range(0, len(files), 1):
        group = files[i : i + 1]
        paths = [src / "depth" / f.with_suffix(".npy").name for f in group]
        if all(p.exists() for p in paths):
            continue
        rgb = np.stack([cv2.imread(str(f))[:, :, ::-1] for f in group])
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
        cam = k.repeat(len(x), 1, 1)
        z = model.infer(x, camera=cam)["depth"][:, 0].float().cpu().numpy()
        assert z.shape == (len(x), 360, 480)
        for file, depth in zip(paths, z, strict=True):
            store(file, depth)
        count += len(z)
        if i % 200 == 0:
            print(
                site,
                i,
                np.percentile(z, [5, 50, 95]),
                time.monotonic() - begin,
                flush=True,
            )
    print(site, count, time.monotonic() - begin, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = load_cpu_model(
        Path(".lab/downloads/unidepth-v2-vits14"), resolution_level=0
    ).cuda()
    for scene in sys.argv[1:]:
        run(net, scene)
