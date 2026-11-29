#!/usr/bin/env python3
"""Bounded common-RGB reconstruction adapters; existing environments stay unchanged."""

from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json

MODEL_ROOT = Path("/home/arthur-u/workbench/model-lab")


def image_identity(
    name: str, directory: Path, images: list[str], ids: list[str]
) -> str:
    """COLMAP resolves symlinks; basenames such as rgb.png are not unique IDs."""
    resolved = (directory / name).resolve()
    mapping = {Path(image).resolve(): ident for image, ident in zip(images, ids)}
    if resolved not in mapping:
        raise ValueError("Unknown COLMAP image path: " + name)
    return mapping[resolved]


def colmap(images: list[str], ids: list[str], output: Path, camera: dict) -> dict:
    import pycolmap

    directory = output / "images"
    directory.mkdir()
    for ident, image in zip(ids, images):
        (directory / (ident + ".png")).symlink_to(image)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    k = camera["K"]
    reader.camera_params = ",".join(str(x) for x in (k[0], k[4], k[2], k[5]))
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 2
    extraction.max_image_size = 640
    extraction.sift.max_num_features = 2048
    database = str(output / "database.db")
    pycolmap.extract_features(
        database,
        str(directory),
        camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model="PINHOLE",
        reader_options=reader,
        extraction_options=extraction,
        device=pycolmap.Device.cpu,
    )
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 2
    pycolmap.match_exhaustive(
        database, matching_options=matching, device=pycolmap.Device.cpu
    )
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = 2
    options.random_seed = 42
    options.min_model_size = 3
    options.max_runtime_seconds = 90
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.ba_refine_principal_point = False
    models_path = output / "models"
    models_path.mkdir()
    models = pycolmap.incremental_mapping(
        database, str(directory), str(models_path), options=options
    )
    poses = {}
    summaries = []
    for component, model in models.items():
        summaries.append(
            {
                "component": component,
                "registered": model.num_reg_images(),
                "points3D": model.num_points3D(),
                "mean_reprojection_error": model.compute_mean_reprojection_error(),
            }
        )
        for image in model.images.values():
            if not image.has_pose:
                continue
            t = np.eye(4)
            t[:3] = image.cam_from_world().matrix()
            poses[image_identity(image.name, directory, images, ids)] = {
                "T_map_camera": np.linalg.inv(t).tolist(),
                "component": str(component),
            }
    return {
        "poses": poses,
        "models": summaries,
        "version": pycolmap.__version__,
        "calibration": "known K; RGB only",
        "optimization": "incremental mapping with local/global bundle adjustment; fixed intrinsics",
    }


def neural(method: str, images: list[str], ids: list[str], output: Path) -> dict:
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no implicit CPU fallback")
    torch.cuda.reset_peak_memory_stats()
    os.environ["HF_HUB_OFFLINE"] = "1"
    source = MODEL_ROOT / ("map-anything" if method == "mapanything" else "mast3r")
    sys.path.insert(0, str(source))
    weights = (
        MODEL_ROOT
        / "weights"
        / ("mapanything-v1" if method == "mapanything" else "mast3r")
    )
    provenance = {
        "source_commit": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "weight_sha256": hash_file(weights / "model.safetensors"),
        "torch": torch.__version__,
    }
    if method == "mapanything":
        from mapanything.models import MapAnything
        from mapanything.utils.image import load_images

        model = (
            MapAnything.from_pretrained(str(weights), local_files_only=True)
            .to("cuda")
            .eval()
        )
        views = load_images(images, resize_mode="longest_side", size=280)
        with torch.inference_mode():
            predictions = model.infer(
                views,
                memory_efficient_inference=True,
                minibatch_size=1,
                use_amp=True,
                amp_dtype="bf16",
                apply_mask=False,
            )
        poses = {
            ident: {
                "T_map_camera": pred["camera_poses"][0].detach().cpu().numpy().tolist(),
                "component": "0",
            }
            for ident, pred in zip(ids, predictions)
        }
        for ident, pred in zip(ids, predictions):
            np.savez_compressed(
                output / (ident + "-geometry.npz"),
                points=pred["pts3d"][0].detach().cpu().numpy(),
                depth=pred["depth_z"][0].detach().cpu().numpy(),
            )
        optimization = "feed-forward multiview; no supplied depth/poses/K"
    else:
        from mast3r.model import AsymmetricMASt3R
        from dust3r.utils.image import load_images
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

        model = (
            AsymmetricMASt3R.from_pretrained(str(weights), local_files_only=True)
            .to("cuda")
            .eval()
        )
        views = load_images(images, size=512)
        pairs = make_pairs(
            views, scene_graph="complete", prefilter=None, symmetrize=True
        )
        predictions = inference(pairs, model, "cuda", batch_size=1, verbose=False)
        # Move model off GPU before global alignment; no concurrent model load.
        model.cpu()
        torch.cuda.empty_cache()
        scene = global_aligner(
            predictions, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer
        )
        loss = scene.compute_global_alignment(
            init="mst", niter=100, schedule="cosine", lr=0.01
        )
        matrices = scene.get_im_poses().detach().cpu().numpy()
        poses = {
            ident: {"T_map_camera": matrix.tolist(), "component": "0"}
            for ident, matrix in zip(ids, matrices)
        }
        for ident, points in zip(ids, scene.get_pts3d()):
            np.save(output / (ident + "-points.npy"), points.detach().cpu().numpy())
        provenance["alignment_loss"] = float(loss)
        optimization = "MASt3R pair pointmaps + DUSt3R global point-cloud alignment; not MASt3R-SfM sparse pipeline"
    return {
        "poses": poses,
        **provenance,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "calibration": "RGB only; intrinsics inferred",
        "optimization": optimization,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method", choices=["pycolmap", "mast3r", "mapanything"], required=True
    )
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--camera", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(a.rgb.read_text())
    images = []
    for row in rows:
        if hash_file(Path(row["rgb"])) != row["sha256"]:
            raise ValueError("Image integrity failed")
        images.append(row["rgb"])
    write_json(
        a.output / "inputs.json",
        {
            "rgb": rows,
            "method": a.method,
            "manifest_sha256": hash_file(a.rgb),
            "ground_truth_used": False,
            "depth_input": False,
        },
    )
    start = time.monotonic()
    ids = [r["id"] for r in rows]
    result = (
        colmap(images, ids, a.output, json.loads(a.camera.read_text()))
        if a.method == "pycolmap"
        else neural(a.method, images, ids, a.output)
    )
    write_json(
        a.output / "estimates-no-GT.json",
        {"method": a.method, **result, "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    main()
