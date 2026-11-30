#!/usr/bin/env python3
"""Bounded common-RGB reconstruction adapters; existing environments stay unchanged."""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.methods.multiview import ColmapOptions, image_identity, reconstruct_pycolmap
from uirs.methods.neural_multiview import reconstruct_mast3r, reconstruct_mapanything

MODEL_ROOT = Path("/home/arthur-u/workbench/model-lab")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method", choices=["pycolmap", "mast3r", "mapanything"], required=True
    )
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--camera", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-features", type=int, default=2048)
    p.add_argument("--max-runtime-s", type=int, default=90)
    p.add_argument("--source", type=Path, help="MASt3R/MapAnything source checkout")
    p.add_argument("--weights", type=Path, help="Local checkpoint directory")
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
        reconstruct_pycolmap(images, ids, a.output, json.loads(a.camera.read_text()),
                             ColmapOptions(max_num_features=a.max_features,
                                           max_runtime_seconds=a.max_runtime_s))
        if a.method == "pycolmap"
        else (reconstruct_mast3r if a.method == "mast3r" else reconstruct_mapanything)(
            images, ids, a.output,
            a.source or MODEL_ROOT / ("mast3r" if a.method == "mast3r" else "map-anything"),
            a.weights or MODEL_ROOT / "weights" / ("mast3r" if a.method == "mast3r" else "mapanything-v1"),
        )
    )
    write_json(
        a.output / "estimates-no-GT.json",
        {"method": a.method, **result, "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    main()
