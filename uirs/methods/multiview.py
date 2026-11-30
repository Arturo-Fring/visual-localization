"""RGB-only calibrated incremental SfM with the installed PyCOLMAP solver.

Output poses are camera-to-component transforms. Each disconnected component
has an arbitrary gauge and unknown metric scale; do not compare translations
with metres without an independent alignment used only during evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class ColmapOptions:
    """Bounded runtime and SIFT settings for a small CPU reconstruction."""

    num_threads: int = 2
    max_image_size: int = 640
    max_num_features: int = 2048
    random_seed: int = 42
    min_model_size: int = 3
    max_runtime_seconds: int = 90

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ValueError("PyCOLMAP options require positive integers")


def validate_reconstruction_inputs(images: list[str], ids: list[str]) -> None:
    """IDs become symlink filenames, so reject duplicates and path traversal."""
    if (len(images) != len(ids) or not images or
            len(set(ids)) != len(ids) or
            any(not re.fullmatch(r"[A-Za-z0-9_-]+", ident) for ident in ids)):
        raise ValueError("Reconstruction requires aligned unique safe image IDs")


def image_identity(name: str, directory: Path, images: list[str], ids: list[str]) -> str:
    """COLMAP resolves symlinks; source basenames such as rgb.png are not IDs."""
    resolved = (directory / name).resolve()
    mapping = {Path(image).resolve(): ident for image, ident in zip(images, ids)}
    if resolved not in mapping:
        raise ValueError("Unknown COLMAP image path: " + name)
    return mapping[resolved]


def reconstruct_pycolmap(
    images: list[str], ids: list[str], output: Path, camera: dict,
    options: ColmapOptions = ColmapOptions(),
) -> dict:
    """Extract SIFT, match all pairs and run incremental mapping with fixed K.

    Input RGB images share one calibrated PINHOLE camera. `K` is row-major
    3×3 with focal lengths in pixels. No depth or ground truth is consumed.
    The output directory must be new; raw database/models remain inspectable.
    """
    import pycolmap

    validate_reconstruction_inputs(images, ids)
    k = camera["K"]
    if (len(k) != 9 or not np.isfinite(k).all() or k[0] <= 0 or k[4] <= 0):
        raise ValueError("Expected finite positive PINHOLE intrinsics K")
    directory = output / "images"
    directory.mkdir()
    for ident, image in zip(ids, images):
        (directory / (ident + ".png")).symlink_to(Path(image).resolve())
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = ",".join(str(x) for x in (k[0], k[4], k[2], k[5]))
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = options.num_threads
    extraction.max_image_size = options.max_image_size
    extraction.sift.max_num_features = options.max_num_features
    database = str(output / "database.db")
    pycolmap.extract_features(
        database, str(directory), camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model="PINHOLE", reader_options=reader,
        extraction_options=extraction, device=pycolmap.Device.cpu,
    )
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = options.num_threads
    pycolmap.match_exhaustive(
        database, matching_options=matching, device=pycolmap.Device.cpu
    )
    pipeline = pycolmap.IncrementalPipelineOptions()
    pipeline.num_threads = options.num_threads
    pipeline.random_seed = options.random_seed
    pipeline.min_model_size = options.min_model_size
    pipeline.max_runtime_seconds = options.max_runtime_seconds
    pipeline.ba_refine_focal_length = False
    pipeline.ba_refine_extra_params = False
    pipeline.ba_refine_principal_point = False
    models_path = output / "models"
    models_path.mkdir()
    models = pycolmap.incremental_mapping(
        database, str(directory), str(models_path), options=pipeline
    )
    poses = {}
    summaries = []
    for component, model in models.items():
        summaries.append({
            "component": component,
            "registered": model.num_reg_images(),
            "points3D": model.num_points3D(),
            "mean_reprojection_error": model.compute_mean_reprojection_error(),
        })
        for image in model.images.values():
            if not image.has_pose:
                continue
            world_to_camera = np.eye(4)
            world_to_camera[:3] = image.cam_from_world().matrix()
            poses[image_identity(image.name, directory, images, ids)] = {
                "T_map_camera": np.linalg.inv(world_to_camera).tolist(),
                "component": str(component),
            }
    return {
        "poses": poses,
        "models": summaries,
        "version": pycolmap.__version__,
        "options": asdict(options),
        "calibration": "known K; RGB only",
        "optimization": "incremental mapping with local/global bundle adjustment; fixed intrinsics",
    }
