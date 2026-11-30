"""Offline adapters for cached ResNet18/512 CosPlace and EigenPlaces weights.

RGB PIL images in, unit-normalized float32 descriptors out. No scene, depth,
poses, ROS or network downloads. The architecture follows the upstream model;
only its constructor's redundant ImageNet/CosPlace downloads are bypassed.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image


class ImageEncoder(Protocol):
    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Return an N x D array of descriptors for RGB images."""
        ...


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ResNetGeMEncoder:
    """Shared published architecture; model identity comes from trained weights.

    GeM pools each channel as (mean(x**p))**(1/p), followed by the trained
    projection and L2 normalization. Both methods use their own learned p and
    projection. A strict state-dict load prevents silently missing parameters.
    """

    def __init__(
        self,
        checkpoint: Path,
        source: Path,
        *,
        width: int = 320,
        height: int = 240,
        threads: int = 2,
    ) -> None:
        import torch
        import torchvision
        from torch import nn
        from torchvision import transforms

        if min(width, height, threads) <= 0:
            raise ValueError("Positive image dimensions and CPU thread count required")
        torch.set_num_threads(threads)
        # Load the cached upstream pooling implementation without executing hubconf.
        layers_path = source / "layers.py"
        spec = importlib.util.spec_from_file_location(
            "uirs_cached_vpr_layers", layers_path
        )
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load {layers_path}")
        layers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(layers)
        model = nn.Module()
        model.backbone = nn.Sequential(
            *list(torchvision.models.resnet18(weights=None).children())[:-2]
        )
        model.aggregation = nn.Sequential(
            layers.L2Norm(),
            layers.GeM(),
            layers.Flatten(),
            nn.Linear(512, 512),
            layers.L2Norm(),
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
        )
        self.model = model.eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((height, width), antialias=True),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.metadata = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256(checkpoint),
            "layers": str(layers_path.resolve()),
            "layers_sha256": sha256(layers_path),
            "architecture_sha256": sha256(
                source / (source.name.replace("_model", "_network") + ".py")
            ),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "resize_hw": [height, width],
            "device": "cpu",
            "threads": threads,
            "normalization": "ImageNet RGB; descriptor L2",
        }

    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        import torch

        if not images:
            return np.empty((0, 512), dtype=np.float32)
        batch = torch.stack([self.transform(image.convert("RGB")) for image in images])
        with torch.inference_mode():
            descriptors = self.model.aggregation(self.model.backbone(batch)).numpy()
        if not np.isfinite(descriptors).all() or not np.allclose(
            np.linalg.norm(descriptors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("VPR model returned invalid descriptors")
        return descriptors
