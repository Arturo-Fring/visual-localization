"""Resumable RGB descriptor extraction, independent of the encoder architecture.

Each input index lists image IDs, absolute RGB paths and SHA256 hashes. A model
identity pins weights, preprocessing and adapter code for one output directory.
Only unit-length finite descriptors are accepted: downstream dot products then
equal cosine similarity. No camera pose, depth or evaluation label is opened.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from PIL import Image

from uirs.methods.vpr import ImageEncoder
from uirs.research.lab import hash_file, write_json


def _checked_vector(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    if (vector.ndim != 1 or not 1 <= vector.size <= 65536
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)):
        raise ValueError("Descriptor must be a finite unit vector")
    return vector


def _encode_one(encoder: ImageEncoder, path: Path) -> np.ndarray:
    with Image.open(path) as image:
        batch = np.asarray(encoder.encode([image.convert("RGB")]))
    if batch.ndim != 2 or batch.shape[0] != 1:
        raise ValueError("Encoder must return one descriptor for one RGB image")
    return _checked_vector(batch[0])


def encode_dataset(
    dataset: Path,
    output: Path,
    encoder: ImageEncoder,
    identity: dict,
    *,
    splits: Sequence[str] = ("reference", "validation", "query"),
) -> dict:
    """Cache descriptors by image content and write ordered N×D split arrays.

    Existing per-image checkpoints are verified before reuse. A failed or
    interrupted run may be invoked again with the same model identity; split
    arrays and indexes are rebuilt from checked checkpoints.
    """
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("Require nonempty distinct dataset splits")
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.json"
    if model_path.exists() and json.loads(model_path.read_text()) != identity:
        raise ValueError("Model/adapter changed: choose a new output directory")
    write_json(model_path, identity)
    cache = output / "frames"
    cache.mkdir(exist_ok=True)
    started = time.monotonic()
    reused = computed = 0
    dimension = None
    for split in splits:
        index = dataset / f"{split}.json"
        frames = json.loads(index.read_text())["frames"]
        if not frames:
            raise ValueError(f"{split} has no frames")
        ids = [row["id"] for row in frames]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{split} has duplicate image IDs")
        vectors = []
        for row in frames:
            path = Path(row["rgb"])
            checksum = row["rgb_sha256"]
            if hash_file(path) != checksum:
                raise ValueError("Image changed: " + str(path))
            destination = cache / (checksum + ".npy")
            if destination.exists():
                try:
                    vector = _checked_vector(np.load(destination, allow_pickle=False))
                except (OSError, ValueError, TypeError) as exc:
                    raise ValueError("Corrupted descriptor cache: " + str(destination)) from exc
                reused += 1
            else:
                vector = _encode_one(encoder, path)
                temporary = destination.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, vector)
                temporary.replace(destination)
                computed += 1
            if dimension is not None and len(vector) != dimension:
                raise ValueError("Descriptor dimension changed between images")
            dimension = len(vector)
            vectors.append(vector)
        array_path = output / f"{split}.npy"
        temporary = array_path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.stack(vectors))
        temporary.replace(array_path)
        write_json(output / f"{split}.json", {
            "ids": ids,
            "input_sha256": hash_file(index),
            "descriptors_sha256": hash_file(array_path),
        })
    summary = {
        "elapsed_seconds": time.monotonic() - started,
        "reused_descriptors": reused,
        "computed_descriptors": computed,
        "descriptor_dimension": dimension,
        "model_sha256": hash_file(model_path),
    }
    write_json(output / "completed.json", summary)
    return summary
