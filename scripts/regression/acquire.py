"""План обследования по станциям Joint. Скрытые позы только для симулятора."""

import sys
from pathlib import Path

import cv2
import numpy as np

O = Path(".lab/regression")
Q = O / "drives/office"
D = Path(".lab/transfer/atlas/office")


def hints():
    a = np.load(".lab/survey_lab/joint/office/map.npz")
    T = a["poses"]
    # Насколько близко уже снимали в обратном направлении?
    x, v = T[:, :3, 3], T[:, :3, 2]
    d = np.linalg.norm(x[:, None] - x, axis=2)
    diff = np.min(d + 3 * (1 + v @ v.T), axis=1)
    result = []
    for _ in range(40):
        i = diff.argmax()
        result.append(a["ids"][i])
        diff = np.minimum(diff, d[i] + 3 * (1 - v @ v[i]))
    return sorted(result)


def plan():
    from drive import plan

    plan("office", 171239, O)
    path = np.load(D / "eval/survey.npy")
    n = len(path) // 2
    poses = []
    groups = {}
    for name, ids, angles in [
        ("pano", range(0, 14 * 106, 14), range(1, 8)),
        ("uniform", range(0, n, 38), [4]),
        ("target", hints(), [4]),
    ]:
        group = []
        for i in ids:
            if name == "pano":
                group.append(i)
            for k in angles:
                p = path[i].copy()
                p[3] += np.pi * k / 4
                group.append(len(path) + len(poses))
                poses.append(p)
        groups[name] = group

    def cost(p):
        return np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1) / 0.5 + abs(
            np.diff(np.unwrap(p[:, 3]))
        ) / (np.pi / 2)

    t = cost(path)
    groups.update(
        prefix=n + int((t[n - 1 :].cumsum() <= 160).sum()),
        first_sec=t[: n - 1].sum(),
        both_sec=t.sum(),
        reverse_sec=t[n - 1 :][: int((t[n - 1 :].cumsum() <= 160).sum())].sum(),
    )
    np.savez(O / "groups.npz", **groups)
    (O / "eval").mkdir(exist_ok=True)
    np.save(O / "eval/survey.npy", poses)


def render():
    from raster import optical
    from render import camera

    cam = camera("office")
    for pth, poses in [
        (Q, np.load(Q / "eval/poses.npy")[::4]),
        (O, np.load(O / "eval/survey.npy")),
    ]:
        (pth / "rgb").mkdir(exist_ok=True)
        for i, p in enumerate(poses):
            out = pth / "rgb" / f"{i:05}.png"
            if out.exists():
                continue
            rgb, z = cam.capture(p[:3], optical(*p[3:]))
            if pth == O:
                np.save(O / f"{i:05}.npy", np.rint(z.clip(0, 60) * 1000).astype("u2"))
            assert cv2.imwrite(
                str(out), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
            )


def salad(missing=False):
    import time

    import torch
    from lab_bookstore_vpr import CHECKPOINTS, HUB, salad_model

    model = (
        salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
        .cuda()
        .eval()
    )
    vec = []
    seconds = []
    with torch.inference_mode():
        ids = np.load(".lab/survey_lab/joint/office/map.npz")["ids"]
        ids = ids[ids % 2 == 1]
        files = (
            [D / "rgb" / f"{i:05}.png" for i in ids]
            if missing
            else sorted((Q / "rgb").glob("*.png"))
        )
        for f in files:
            bgr = cv2.imread(str(f))
            t = time.perf_counter()
            im = cv2.resize(bgr[:, :, ::-1], (336, 252), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(im[None]).cuda().float() / 255
            x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
                [0.229, 0.224, 0.225]
            )
            vec.append(model(x.permute(0, 3, 1, 2)).cpu().numpy()[0])
            seconds.append(time.perf_counter() - t)
    np.savez(
        O / ("odd.npz" if missing else "salad.npz"),
        ids=ids if missing else np.arange(len(files)),
        vec=vec,
        seconds=seconds,
        vram=torch.cuda.max_memory_allocated(),
    )


if __name__ == "__main__":
    {"plan": plan, "render": render, "salad": salad, "odd": lambda: salad(True)}[
        sys.argv[1]
    ]()
