#!/usr/bin/env python3
"""Extract cached VPR descriptors with input-keyed per-image resume checkpoints."""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.methods.vpr import ResNetGeMEncoder
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", choices=["eigenplaces", "cosplace"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hub = Path.home() / ".cache/torch/hub"
    checkpoint = hub / "checkpoints" / f"ResNet18_512_{args.model}.pth"
    source = hub / f"gmberton_{args.model}_main" / f"{args.model}_model"
    encoder = ResNetGeMEncoder(checkpoint, source)
    identity = {
        **encoder.metadata,
        "adapter_sha256": hash_file(ROOT / "uirs/methods/vpr.py"),
        "method": args.model,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.output / "model.json"
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError("Model/adapter changed: choose a new output directory")
    write_json(metadata, identity)
    cache = args.output / "frames"
    cache.mkdir(exist_ok=True)
    started = time.monotonic()
    reused, computed = 0, 0
    for split in ("reference", "validation", "query"):
        index = args.dataset / f"{split}.json"
        frames = json.loads(index.read_text())["frames"]
        vectors = []
        for row in frames:
            image = Path(row["rgb"])
            if hash_file(image) != row["rgb_sha256"]:
                raise ValueError("Image changed")
            destination = cache / (row["rgb_sha256"] + ".npy")
            if destination.exists():
                reused += 1
                descriptor = np.load(destination, allow_pickle=False)
                if (
                    descriptor.shape != (512,)
                    or not np.isfinite(descriptor).all()
                    or not np.isclose(np.linalg.norm(descriptor), 1, atol=1e-4)
                ):
                    raise ValueError("Corrupted descriptor cache")
            else:
                computed += 1
                with Image.open(image) as rgb:
                    descriptor = encoder.encode([rgb])[0]
                temporary = destination.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, descriptor)
                temporary.replace(destination)
            vectors.append(descriptor)
        np.save(args.output / f"{split}.npy", np.stack(vectors))
        write_json(
            args.output / f"{split}.json",
            {
                "ids": [row["id"] for row in frames],
                "input_sha256": hash_file(index),
                "descriptors_sha256": hash_file(args.output / f"{split}.npy"),
            },
        )
        print(f"{args.model} {split}: {len(vectors)} descriptors", flush=True)
    write_json(
        args.output / "completed.json",
        {
            "elapsed_seconds": time.monotonic() - started,
            "reused_descriptors": reused,
            "computed_descriptors": computed,
            "model_sha256": hash_file(metadata),
        },
    )


if __name__ == "__main__":
    main()
