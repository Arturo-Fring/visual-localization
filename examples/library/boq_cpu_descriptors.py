"""Извлечь BoQ ResNet50-дескрипторы восьми Small House RGB на CPU."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".lab/sources/Bag-of-Queries"))
from uirs.research.resources import require_memory_headroom


def run() -> dict:
    """Переиспользовать одну модель и сохранить косинусное сходство видов."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    limit = 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    import numpy as np
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from hubconf import VPRModel
    from backbones import ResNet
    from boq import BoQ

    torch.set_num_threads(1)
    backbone = ResNet(backbone_name="resnet50", crop_last_block=True,
                      pretrained=False, unfreeze_n_blocks=0)
    model = VPRModel(backbone, BoQ(in_channels=backbone.out_channels,
                                   proj_channels=512, num_queries=64,
                                   num_layers=2, row_dim=32))
    checkpoint = ROOT / ".lab/downloads/boq-resnet50/resnet50_16384.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    transform = T.Compose([T.ToTensor(), T.Resize((384, 384),
                           interpolation=T.InterpolationMode.BICUBIC,
                           antialias=True),
                           T.Normalize([.485, .456, .406], [.229, .224, .225])])
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    observations = json.loads((capture / "observations.json").read_text())
    chosen = [observations[i] for i in (0, 5, 10, 15, 16, 21, 26, 31)]
    descriptors = []
    times = []
    with torch.inference_mode():
        for row in chosen:
            image = Image.open(capture / row["rgb"]).convert("RGB")
            started = perf_counter()
            descriptor, _ = model(transform(image)[None])
            times.append(perf_counter() - started)
            descriptors.append(descriptor[0].numpy())
    matrix = np.stack(descriptors)
    similarities = matrix @ matrix.T
    output = ROOT / ".lab/results/boq-resnet50-cpu-2026-12-04"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "descriptors.npz", ids=np.array([r["id"] for r in chosen]),
                        descriptors=matrix)
    preview = ((np.clip(similarities, 0, 1) * 255)).astype(np.uint8)
    Image.fromarray(preview).resize((384, 384), Image.Resampling.NEAREST).save(
        ROOT / "docs/lab_evidence/2026-12-04/boq-similarity.png")
    report = {"model": "BoQ ResNet50 16384", "source_commit": "1a4965ea7dfd9bd0dd846adf7a0e430f68101d12",
              "views": [r["id"] for r in chosen], "descriptor_shape": list(matrix.shape),
              "norm_range": [float(np.min(np.linalg.norm(matrix, axis=1))),
                             float(np.max(np.linalg.norm(matrix, axis=1)))],
              "seconds_per_view": times,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "similarity": similarities.tolist(),
              "limitations": "Только восемь reference видов одной сцены; независимая локализация не измерена."}
    (ROOT / "docs/lab_evidence/2026-12-04/boq-cpu.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
