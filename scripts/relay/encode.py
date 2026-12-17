"""Два авторских признака по RGB. Z используется только для опорных изображений."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from features import local
from PIL import Image

from uirs.methods.vpr import ResNetGeMEncoder

ROOT = Path(".lab/relay")


def model(save=True, device="cuda"):
    hub = Path.home() / ".cache/torch/hub"
    m = ResNetGeMEncoder(
        hub / "checkpoints/ResNet18_512_eigenplaces.pth",
        hub / "gmberton_eigenplaces_main/eigenplaces_model",
        threads=1,
    )
    m.model.to(device)
    if save:
        (ROOT / "model.json").write_text(
            json.dumps({**m.metadata, "device": device}, indent=2)
        )
    return m


def key(frame):
    rgb = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
    p, d = local(rgb)
    a = {"p": p, "d": d.astype("f2")}
    if frame.parent.name == "world":
        z = np.load(frame.with_suffix(".npy"))
        x, y = np.rint(p).astype(int).T
        depth = z[y, x]
        smooth = (cv2.dilate(z, None) - cv2.erode(z, None))[y, x] < 0.08 * depth
        keep = (depth > 0.25) & (depth < 15) & smooth
        ids = np.flatnonzero(keep)[:400]
        a = {"p": p[ids], "d": d[ids].astype("f2"), "z": depth[ids]}
    return rgb, a, hashlib.sha256(rgb.tobytes()).hexdigest()


def files(name):
    if name.startswith("ood"):
        folder = Path(".lab/studio/drives") / name[4:] / "rgb"
        return sorted(folder.glob("?????.png"))[:480]
    if name.startswith("room-"):
        return sorted(
            (ROOT.parent / "studio" / "drives" / name[5:] / "rgb").glob("?????.png")
        )
    folder = ROOT / name
    n = 5700 if name == "world" else len(np.load(folder / "dt.npy"))
    return [folder / f"{i:05}.png" for i in range(n)]


@torch.inference_mode()
def run(m, name):
    frames = files(name)
    dest = ROOT / "features" / name
    dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(frames), 32):
            batch = frames[i : i + 32]
            file = dest / f"{i // 32:04}.npz"
            if file.exists():
                continue
            for _ in range(180):
                if batch[-1].exists():
                    break
                time.sleep(1)
            rows = list(pool.map(key, batch))
            tensor = torch.stack(
                [m.transform(Image.fromarray(rgb)) for rgb, _, _ in rows]
            ).cuda()
            vec = m.model.aggregation(m.model.backbone(tensor)).cpu().numpy()
            arrays = {k: np.concatenate([a[k] for _, a, _ in rows]) for k in rows[0][1]}
            lengths = [len(a["p"]) for _, a, _ in rows]
            np.savez(
                dest / "next.npz",
                vec=vec,
                counts=lengths,
                hashes=[h for _, _, h in rows],
                **arrays,
            )
            (dest / "next.npz").replace(file)
            if i % 640 == 0:
                print(name, i, round(time.monotonic() - t, 1), flush=True)
    print(name, len(frames), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    m = model()
    for name in sys.argv[1:]:
        run(m, name)
