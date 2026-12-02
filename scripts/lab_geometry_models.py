#!/usr/bin/env python3
"""Ограниченные RGB-адаптеры реконструкции без изменения рабочих окружений."""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.methods.multiview import ColmapOptions, image_identity
from uirs.workflows.reconstruction import reconstruct_rgb, validate_rgb_rows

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
    validate_rgb_rows(rows)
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
    source = a.source or MODEL_ROOT / ("mast3r" if a.method == "mast3r" else "map-anything")
    weights = a.weights or MODEL_ROOT / "weights" / ("mast3r" if a.method == "mast3r" else "mapanything-v1")
    result = reconstruct_rgb(
        a.method, rows, a.output,
        camera=json.loads(a.camera.read_text()) if a.camera else None,
        source=source, weights=weights,
        colmap_options=ColmapOptions(max_num_features=a.max_features,
                                     max_runtime_seconds=a.max_runtime_s),
    )
    write_json(
        a.output / "estimates-no-GT.json",
        {"method": a.method, **result, "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    main()
