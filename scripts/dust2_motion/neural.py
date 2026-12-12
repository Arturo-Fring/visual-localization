"""Авторские Pi3 и Pi3X в перекрывающихся окнах. Никаких поз извне."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from common import D, K, rgb
from safetensors import safe_open


def model(kind):
    sys.path.insert(0, ".lab/sources/Pi3")
    if kind == "pi":
        from pi3.models.pi3 import Pi3 as Net

        prefix = "33580e47"
    else:
        from pi3.models.pi3x import Pi3X as Net

        prefix = "69972d6e"
    path = next(Path(".lab/weights").glob(prefix + "*.safetensors"))
    # Инициализация на meta и перенос по тензору без двойной копии в RAM.
    from functools import partial
    from unittest.mock import patch

    with (
        patch.object(torch, "linspace", partial(torch.linspace, device="cpu")),
        torch.device("meta"),
    ):
        net = Net()
    with safe_open(path, framework="pt", device="cpu") as src:
        state = {k: src.get_tensor(k).cuda() for k in src.keys()}  # noqa: SIM118
    net.load_state_dict(state, strict=True, assign=True)
    if kind == "pix":
        del state
        net.encoder.bfloat16()
        net.decoder.bfloat16()
        torch.cuda.empty_cache()
    return net.eval()


@torch.inference_mode()
def run(kind):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    out = D / kind
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    net = model(kind)
    print("loaded", time.monotonic() - start)
    ids = np.arange(0, len(list((D / "rgb").glob("*.png"))), 8)
    w, h = 336, 252
    k = K.copy()
    k[:2, 2] += 0.5
    k[:2] *= w / 480
    for i in [*list(range(0, len(ids) - 8, 4)), len(ids) - 9]:
        path = out / f"{i:04}.npz"
        if path.exists():
            continue
        seq = ids[i : i + 9]
        ims = np.stack(
            [cv2.resize(rgb(j), (w, h), interpolation=cv2.INTER_AREA) for j in seq]
        )
        batch = torch.from_numpy(ims).cuda().permute(0, 3, 1, 2).float()[None] / 255.0
        kw = (
            {
                "intrinsics": torch.tensor(
                    k, dtype=torch.float32, device="cuda"
                ).repeat(1, len(seq), 1, 1)
            }
            if kind == "pix"
            else {}
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = net(batch, **kw)

        def arr(a):
            return a[0].detach().float().cpu().numpy()

        poses = arr(r["camera_poses"])
        z = arr(r["local_points"][..., 2])
        conf = arr(torch.sigmoid(r["conf"][..., 0]))
        assert np.isfinite(poses).all() and np.isfinite(z).all()
        np.savez(path, ids=seq, T=poses, z=z.astype("f2"), conf=conf.astype("f2"))
        del r
        if i % 40 == 0:
            print(
                i,
                round(time.monotonic() - start, 2),
                np.percentile(z, [5, 50, 95]),
                np.mean(conf),
                round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
    print("seconds", time.monotonic() - start)


if __name__ == "__main__":
    run(sys.argv[1])
