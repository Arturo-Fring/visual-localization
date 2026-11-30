#!/usr/bin/env python3
"""Export a real observation graph from COLMAP's shared reconstructed points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.methods.multiview import image_identity
from uirs.research.geometric_graph import covisibility_edges
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-shared", type=int, default=3)
    args = parser.parse_args()
    import pycolmap

    rows = json.loads(args.rgb.read_text())
    images = [row["rgb"] for row in rows]
    ids = [row["id"] for row in rows]
    reconstruction = pycolmap.Reconstruction(str(args.reconstruction / "models" / "0"))
    image_dir = args.reconstruction / "images"
    tracks = {}
    for image in reconstruction.images.values():
        ident = image_identity(image.name, image_dir, images, ids)
        tracks[ident] = [point.point3D_id for point in image.points2D if point.has_point3D()]
    edges = covisibility_edges(tracks, args.min_shared)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "covisibility.json", {
        "schema_version": 1,
        "nodes": [{"id": ident, "rgb": image, "registered": ident in tracks,
                   "tracked_points": len(set(tracks.get(ident, [])))}
                  for ident, image in zip(ids, images)],
        "edges": edges,
        "min_shared": args.min_shared,
        "reconstruction_sha256": hash_file(args.reconstruction / "models" / "0" / "points3D.bin"),
        "rgb_manifest_sha256": hash_file(args.rgb),
        "semantics": "shared SfM 3D landmarks, not physical traversability or VPR similarity",
    })
    print(json.dumps({"nodes": len(ids), "registered": len(tracks), "edges": len(edges)}))


if __name__ == "__main__":
    main()
