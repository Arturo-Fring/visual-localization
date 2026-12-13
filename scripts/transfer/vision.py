"""Общий кэш измерений для всех методов. Обрабатывает исключительно файлы RGB."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from cache_guard import digest, signature
from features import local

ROOT = Path(".lab/transfer")


def paths(tag):
    folder = ROOT / tag / "rgb"
    files = sorted(folder.glob("?????.png"))
    if (
        len(files)
        != (
            len(files)
            if tag.startswith("atlas") or tag == "boundary"
            else 600
            if "apartment_1" in tag or "apartment_2" in tag
            else 1200
        )
        or not files
    ):
        raise ValueError(f"Некорректное число изображений в {folder}")
    assert all(int(f.stem) == i for i, f in enumerate(files))
    return files


def key(file):
    dest = file.parent.parent / "keys" / (file.stem + ".npz")
    sig = digest(file)
    if dest.exists():
        with np.load(dest) as z:
            if str(z.get("hash", "")) == sig:
                return
    p, d = local(cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB))
    np.savez(dest, p=p, d=d, hash=sig)


def networks(tags):
    import torch
    from appearance import (
        CHECKPOINTS,
        HUB,
        SegformerForSemanticSegmentation,
        salad_model,
    )

    torch.set_num_threads(1)
    sem = (
        SegformerForSemanticSegmentation.from_pretrained(
            ".lab/dust2/field/segformer", local_files_only=True
        )
        .cuda()
        .eval()
    )
    salad = (
        salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
        .cuda()
        .eval()
    )

    def get(f):
        image = cv2.imread(str(f))[:, :, ::-1]
        return cv2.resize(image, (512, 512)), cv2.resize(
            image, (336, 252), interpolation=cv2.INTER_AREA
        )

    def norm(batch):
        x = torch.from_numpy(np.stack(batch)).cuda().float() / 255
        return (
            (x - x.new_tensor([0.485, 0.456, 0.406]))
            / x.new_tensor([0.229, 0.224, 0.225])
        ).permute(0, 3, 1, 2)

    with torch.inference_mode(), ThreadPoolExecutor(4) as pool:
        for tag in tags:
            files = paths(tag)
            if tag.startswith("atlas"):
                files = files[::2]
            sig = signature(files, "salad-segformer-v1")
            out = ROOT / tag / "appearance.npz"
            if out.exists() and str(np.load(out)["sig"]) == sig:
                continue
            hist = []
            vec = []
            t = time.perf_counter()
            for i in range(0, len(files), 8):
                a, b = zip(*pool.map(get, files[i : i + 8]), strict=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    log = sem(pixel_values=norm(a)).logits
                hist.append(log.float().softmax(1).mean((2, 3)).cpu().numpy())
                vec.append(salad(norm(b)).cpu().numpy())
            np.savez(
                out,
                hist=np.vstack(hist),
                vec=np.vstack(vec),
                ids=[int(f.stem) for f in files],
                sig=sig,
                ms=(time.perf_counter() - t) * 1000 / len(files),
            )
            print(tag, len(files), round(time.perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "keys":
        for name in sys.argv[2:]:
            (ROOT / name / "keys").mkdir(exist_ok=True)
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(key, paths(name)))
            print(name, flush=True)
    else:
        networks(sys.argv[2:])
