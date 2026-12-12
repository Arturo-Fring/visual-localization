"""Авторские модели на общих RGB-окнах. Выход — камера в мире и оптическая Z."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from common import D, K, rgb

U = Path.home() / "workbench/model-lab"
W, H = 336, 252


def cpu(arr):
    return arr.detach().float().cpu().numpy()


def invert(ex):
    t = np.tile(np.eye(4), (len(ex), 1, 1))
    t[:, :3] = ex[:, :3]
    return np.linalg.inv(t)


def load(method):
    if method == "pix":
        from neural import model

        net = model("pix")
        k = K.copy()
        k[:2, 2] += 0.5
        k[:2] *= W / 480

        def predict(ims):
            imgs = batch(ims)
            intr = torch.tensor(k, dtype=torch.float32, device="cuda").repeat(
                1, len(ims), 1, 1
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = net(imgs, intrinsics=intr)
            return (
                cpu(r["camera_poses"][0]),
                cpu(r["local_points"][0, ..., 2]),
                cpu(torch.sigmoid(r["conf"][0, ..., 0])),
            )
    elif method == "vggt":
        from functools import partial
        from unittest.mock import patch

        sys.path.insert(0, ".lab/sources/VGGT")
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        with (
            patch.object(torch, "linspace", partial(torch.linspace, device="cpu")),
            torch.device("meta"),
        ):
            net = VGGT(enable_point=False, enable_track=False)
        state = torch.load(
            next(Path(".lab/weights").glob("d15bf50a*.pt")),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        dst = {}
        for key in net.state_dict():
            val = state[key]
            dst[key] = val.to(
                "cuda",
                dtype=torch.bfloat16
                if key.startswith("aggregator.") and val.is_floating_point()
                else val.dtype,
            )
        net.load_state_dict(dst, strict=True, assign=True)
        net.cuda().eval()

        def predict(ims):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens, idx = net.aggregator(batch(ims))
            tokens = [v.float() if v is not None else None for v in tokens]
            pose = net.camera_head(tokens)[-1]
            z, c = net.depth_head(tokens, images=batch(ims), patch_start_idx=idx)
            ex, intr = pose_encoding_to_extri_intri(pose, (H, W))
            return invert(cpu(ex[0])), cpu(z[0, ..., 0]), cpu(c[0]), cpu(intr[0])
    elif method == "da3":
        sys.path.extend(
            [
                ".lab/sources/depth-anything-3/src",
                ".lab/envs/da3-small-cpu/lib/python3.12/site-packages",
            ]
        )
        from depth_anything_3.api import DepthAnything3

        net = (
            DepthAnything3.from_pretrained(
                ".lab/downloads/depth-anything-3-small", local_files_only=True
            )
            .cuda()
            .eval()
        )

        def predict(ims):
            r = net.inference(ims, process_res=W)
            return invert(r.extrinsics), r.depth, r.conf
    elif method in ["map", "mapk"]:
        sys.path.insert(0, str(U / "map-anything"))
        from mapanything.models import MapAnything
        from mapanything.utils.image import preprocess_inputs

        net = (
            MapAnything.from_pretrained(
                str(U / "weights/mapanything-v1"), local_files_only=True
            )
            .eval()
            .cuda()
        )

        def predict(ims):
            views = [{"img": im} for im in ims]
            if method == "mapk":
                for view in views:
                    view["intrinsics"] = K.astype("f")
            v = preprocess_inputs(views, resize_mode="longest_side", size=W)
            r = net.infer(
                v,
                memory_efficient_inference=True,
                minibatch_size=1,
                use_amp=True,
                amp_dtype="bf16",
                apply_mask=False,
                mask_edges=False,
            )

            def stack(key):
                return np.stack([cpu(o[key][0]) for o in r]).squeeze()

            return stack("camera_poses"), stack("depth_z"), stack("conf")
    else:
        raise ValueError(method)
    return predict


def batch(ims):
    a = np.stack([cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) for im in ims])
    return torch.from_numpy(a).cuda().permute(0, 3, 1, 2).float()[None] / 255.0


@torch.inference_mode()
def run(method, mode):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    start = time.monotonic()
    predict = load(method)
    ids = np.arange(0, len(list((D / "rgb").glob("*.png"))), 8)
    out = D / method
    out.mkdir(exist_ok=True)
    windows = list(range(0, len(ids) - 8, 4))
    if windows[-1] != len(ids) - 9:
        windows.append(len(ids) - 9)
    if mode == "pilot":
        windows = [windows[i] for i in np.linspace(0, len(windows) - 1, 12, dtype=int)]
    if mode == "smoke":
        windows = [0]
    print(
        "loaded",
        method,
        len(ids),
        len(windows),
        round(time.monotonic() - start, 2),
        flush=True,
    )
    for j, i in enumerate(windows):
        f = out / f"{i:04}.npz"
        if f.exists():
            continue
        seq = ids[i : i + 9]
        t = time.monotonic()
        T, z, c, *intr = predict([rgb(k) for k in seq])
        assert z.shape == c.shape == (len(seq), H, W), (z.shape, c.shape)
        assert T.shape == (len(seq), 4, 4) and all(
            np.isfinite(v).all() for v in (T, z, c)
        ), T.shape
        temp = f.with_suffix(".tmp.npz")
        np.savez(
            temp,
            intrinsics=intr[0] if intr else np.empty(0),
            ids=seq,
            T=T,
            z=np.clip(z, -65000, 65000).astype("f2"),
            conf=np.clip(c, -65000, 65000).astype("f2"),
            seconds=time.monotonic() - t,
        )
        temp.replace(f)
        if j % 12 == 0:
            print(
                i,
                np.percentile(z, [5, 50, 95]),
                np.percentile(c, [5, 50, 95]),
                round(time.monotonic() - start, 2),
                round(torch.cuda.max_memory_reserved() / 2**30, 3),
                flush=True,
            )
    print("elapsed", time.monotonic() - start)


if __name__ == "__main__":
    run(*sys.argv[1:])
