"""Авторские веса SegFormer и DINOv2-SALAD. Единственный вход — RGB."""

import sys
import time

import cv2
import numpy as np
import torch
from lab_bookstore_vpr import CHECKPOINTS, HUB, salad_model
from measure import ROOT, Z, source
from transformers import SegformerForSemanticSegmentation


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sem = (
        SegformerForSemanticSegmentation.from_pretrained(
            ROOT / "field/segformer", local_files_only=True
        )
        .cuda()
        .eval()
    )
    salad = (
        salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
        .cuda()
        .eval()
    )
    ref = np.vstack(
        [np.load(ROOT / "topology" / s / "ref_salad.npy") for s in ("court", "vault")]
    )
    for tag in sys.argv[1:]:
        folder, ids = source(tag)
        hist = []
        vec = []
        t = time.perf_counter()
        for i in range(0, len(ids), 8):
            batch = [
                cv2.imread(str(folder / f"{j:05}.png"))[:, :, ::-1]
                for j in ids[i : i + 8]
            ]

            def prep(size, kind, batch=batch):
                x = (
                    torch.from_numpy(
                        np.stack(
                            [cv2.resize(b, size, interpolation=kind) for b in batch]
                        )
                    )
                    .cuda()
                    .float()
                    / 255
                )
                return (
                    (x - x.new_tensor([0.485, 0.456, 0.406]))
                    / x.new_tensor([0.229, 0.224, 0.225])
                ).permute(0, 3, 1, 2)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = sem(pixel_values=prep((512, 512), cv2.INTER_LINEAR)).logits
            hist.append(logits.float().softmax(1).mean((2, 3)).cpu().numpy())
            if tag.startswith("new"):
                vec.append(salad(prep((336, 252), cv2.INTER_AREA)).cpu().numpy())
        desc = np.vstack(vec) if vec else np.load(ROOT / tag / "salad.npy")[1152:]
        sim = desc @ ref.T
        ms = (time.perf_counter() - t) * 1000 / len(ids)
        np.savez(Z / tag / "appearance.npz", semantic=np.vstack(hist), sim=sim, ms=ms)
        print(tag, ms, flush=True)


if __name__ == "__main__":
    run()
