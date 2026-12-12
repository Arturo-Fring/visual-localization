"""Гистограмма семантических классов ADE20K по опорным видам, без запросов."""

import cv2
import numpy as np
import torch
from common import rgb
from field_data import ROOT, Map, P
from transformers import SegformerForSemanticSegmentation


@torch.inference_mode()
def run():
    model = (
        SegformerForSemanticSegmentation.from_pretrained(
            ROOT / "segformer", local_files_only=True
        )
        .cuda()
        .eval()
    )
    m = Map()
    ids = m.ids[m.anchor]
    out = []
    for i in range(0, len(ids), 8):
        batch = np.stack(
            [
                cv2.resize(rgb(j), (512, 512), interpolation=cv2.INTER_LINEAR)
                for j in ids[i : i + 8]
            ]
        )
        x = torch.from_numpy(batch).cuda().float() / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(pixel_values=x.permute(0, 3, 1, 2)).logits
        out.append(logits.float().softmax(1).mean((2, 3)).cpu().numpy())
    hist = np.concatenate(out)
    np.savez(
        P / "semantic.npz",
        hist=hist,
        labels=[model.config.id2label[i] for i in range(hist.shape[1])],
    )
    print(P, hist.shape, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run()
