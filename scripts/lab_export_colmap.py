#!/usr/bin/env python3
"""Re-export existing COLMAP models without rerunning extraction or reconstruction."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lab_geometry_models import image_identity
from uirs.research.lab import write_json, hash_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "rgb", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(a.rgb.read_text())
    ids = [r["id"] for r in rows]
    images = [r["rgb"] for r in rows]
    result = json.loads((a.run / "estimates-no-GT.json").read_text())
    result["poses"] = {}
    for folder in sorted((a.run / "models").iterdir()):
        if not folder.is_dir():
            continue
        model = pycolmap.Reconstruction(str(folder))
        for image in model.images.values():
            if not image.has_pose:
                continue
            ident = image_identity(image.name, a.run / "images", images, ids)
            t = np.eye(4)
            t[:3] = image.cam_from_world().matrix()
            result["poses"][ident] = {
                "T_map_camera": np.linalg.inv(t).tolist(),
                "component": folder.name,
            }
    result["reexport_from"] = str(a.run)
    result["original_estimates_sha256"] = hash_file(a.run / "estimates-no-GT.json")
    write_json(a.output / "estimates-no-GT.json", result)


if __name__ == "__main__":
    main()
