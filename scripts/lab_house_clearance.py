#!/usr/bin/env python3
"""Extract collision plan and a conservative free-space grid for route authoring."""

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
from shapely.geometry import mapping, Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.scene_geometry import collision_shapes, projected_surfaces
from uirs.research.lab import write_json, hash_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    source = Path.home() / "youbot_sim_ws/src/aws-robomaker-small-house-world"
    shapes, files = collision_shapes(
        source / "worlds/small_house.world", source / "models"
    )
    raw = []
    inflated = []
    records = []
    for record in shapes:
        shape = projected_surfaces(record["triangles"], 0)
        if shape is None:
            continue
        padded = projected_surfaces(record["triangles"], 0.6)
        raw.append(shape)
        inflated.append(padded)
        records.append(
            {
                "name": record["name"],
                "raw": mapping(shape),
                "inflated": mapping(padded),
                "z_bounds": [
                    float(record["vertices"][:, 2].min()),
                    float(record["vertices"][:, 2].max()),
                ],
            }
        )
    union = unary_union(inflated)
    xs = np.arange(-10, 7, 0.1)
    ys = np.arange(-7, 6, 0.1)
    free = np.array([[not union.intersects(Point(x, y)) for x in xs] for y in ys])
    np.savez(a.output / "grid.npz", free=free, x=xs, y=ys)
    write_json(
        a.output / "collision-map.json",
        {
            "footprint_radius_m": 0.6,
            "robot_height_slab_m": [0.04, 1.2],
            "assumption": "upright robot with stowed arm, triangle surface projection; floor plane assumed traversable where free",
            "obstacles": records,
            "source_hashes": {str(f): hash_file(f) for f in sorted(files)},
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(
        free,
        origin="lower",
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap="Greys_r",
        alpha=0.6,
    )
    for record, shape in zip(records, raw):
        parts = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
        for part in parts:
            if part.geom_type == "Polygon":
                x, y = part.exterior.xy
                ax.fill(x, y, color="slategrey")
        c = shape.centroid
        ax.text(c.x, c.y, record["name"].split("/")[0], fontsize=4)
    ax.set(
        xlabel="World x (m)",
        ylabel="World y (m)",
        title="SDF collision projection; grey halo = 0.6 m robot clearance",
        aspect="equal",
    )
    fig.tight_layout()
    fig.savefig(a.output / "floor-plan.png", dpi=180)
    print(
        "collision shapes",
        len(shapes),
        "obstacles",
        len(records),
        "free grid cells",
        int(free.sum()),
    )


if __name__ == "__main__":
    main()
