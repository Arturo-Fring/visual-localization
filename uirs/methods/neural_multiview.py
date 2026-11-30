"""Independent RGB-only MASt3R and MapAnything reconstruction adapters.

Each call consumes ordered image paths and IDs, writes estimated poses and
per-view geometry, and returns provenance. Neither method reads depth or
ground truth. Camera translation scale is method-dependent and must be
aligned only during evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

from uirs.research.lab import hash_file


@dataclass(frozen=True)
class NeuralOptions:
    image_size: int = 280
    max_views: int = 16
    torch_threads: int = 2
    seed: int = 42
    alignment_iterations: int = 100

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ValueError("Neural options require positive integers")


def validate_neural_inputs(
    images: list[str], ids: list[str], output: Path,
    options: NeuralOptions = NeuralOptions(),
) -> None:
    """Guard filename safety and the quadratic MASt3R pair budget."""
    if (not images or len(images) != len(ids) or len(set(ids)) != len(ids)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", ident) for ident in ids)):
        raise ValueError("Reconstruction requires aligned unique safe image IDs")
    if len(images) > options.max_views:
        raise ValueError(f"At most {options.max_views} views per neural run")
    if not output.is_dir():
        raise ValueError("Output directory must already exist")


def _prepare(
    source: Path, weights: Path, options: NeuralOptions,
) -> tuple[object, dict]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no implicit CPU fallback")
    if not source.is_dir() or not (weights / "model.safetensors").is_file():
        raise FileNotFoundError("Expected local source checkout and model.safetensors")
    torch.set_num_threads(options.torch_threads)
    torch.manual_seed(options.seed)
    torch.cuda.reset_peak_memory_stats()
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(source))
    provenance = {
        "source_commit": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "weight_sha256": hash_file(weights / "model.safetensors"),
        "torch": torch.__version__,
        "options": asdict(options),
    }
    return torch, provenance


def reconstruct_mapanything(
    images: list[str], ids: list[str], output: Path, source: Path, weights: Path,
    options: NeuralOptions = NeuralOptions(),
) -> dict:
    """Feed-forward MapAnything inference without supplied depth, poses or K."""
    validate_neural_inputs(images, ids, output, options)
    import numpy as np
    torch, provenance = _prepare(source, weights, options)
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    model = MapAnything.from_pretrained(str(weights), local_files_only=True).to("cuda").eval()
    views = load_images(images, resize_mode="longest_side", size=options.image_size)
    with torch.inference_mode():
        predictions = model.infer(
            views, memory_efficient_inference=True, minibatch_size=1,
            use_amp=True, amp_dtype="bf16", apply_mask=False,
        )
    if len(predictions) != len(ids):
        raise RuntimeError("MapAnything returned a different number of views")
    poses = {}
    for ident, pred in zip(ids, predictions):
        poses[ident] = {
            "T_map_camera": pred["camera_poses"][0].detach().cpu().numpy().tolist(),
            "component": "0",
        }
        np.savez_compressed(
            output / f"{ident}-geometry.npz",
            points=pred["pts3d"][0].detach().cpu().numpy(),
            depth=pred["depth_z"][0].detach().cpu().numpy(),
        )
    return {
        "poses": poses, **provenance,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "calibration": "RGB only; intrinsics inferred",
        "optimization": "feed-forward multiview; no supplied depth/poses/K",
    }


def reconstruct_mast3r(
    images: list[str], ids: list[str], output: Path, source: Path, weights: Path,
    options: NeuralOptions = NeuralOptions(image_size=512),
) -> dict:
    """MASt3R pair pointmaps with DUSt3R global point-cloud alignment."""
    validate_neural_inputs(images, ids, output, options)
    import numpy as np
    torch, provenance = _prepare(source, weights, options)
    from mast3r.model import AsymmetricMASt3R
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

    model = AsymmetricMASt3R.from_pretrained(str(weights), local_files_only=True).to("cuda").eval()
    views = load_images(images, size=options.image_size)
    pairs = make_pairs(views, scene_graph="complete", prefilter=None, symmetrize=True)
    predictions = inference(pairs, model, "cuda", batch_size=1, verbose=False)
    model.cpu()
    torch.cuda.empty_cache()
    scene = global_aligner(
        predictions, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer
    )
    loss = scene.compute_global_alignment(
        init="mst", niter=options.alignment_iterations, schedule="cosine", lr=0.01
    )
    matrices = scene.get_im_poses().detach().cpu().numpy()
    if len(matrices) != len(ids):
        raise RuntimeError("MASt3R alignment returned a different number of views")
    poses = {
        ident: {"T_map_camera": matrix.tolist(), "component": "0"}
        for ident, matrix in zip(ids, matrices)
    }
    for ident, points in zip(ids, scene.get_pts3d()):
        np.save(output / f"{ident}-points.npy", points.detach().cpu().numpy())
    return {
        "poses": poses, **provenance, "alignment_loss": float(loss),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "calibration": "RGB only; intrinsics inferred",
        "optimization": "MASt3R pair pointmaps + DUSt3R global point-cloud alignment; not MASt3R-SfM sparse pipeline",
    }
