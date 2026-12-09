#!/usr/bin/env python3
"""Самостоятельно выбрать кадры по RGB-D перекрытию собственного набора."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.lab_compare_dominating_views import load_views
from uirs.research.dominating_views import (
    dominating_views, visible_voxels, voxel_overlap_graph,
)


def main() -> None:
    """Показать выбранные ID без запуска большого исследовательского Workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Каталог с camera.json и observations.json")
    parser.add_argument("--threshold", type=float, default=0.03)
    args = parser.parse_args()
    views = load_views(args.capture)
    voxels = {view.name: visible_voxels(view, voxel_m=0.3, pixel_stride=4)
              for view in views}
    graph = voxel_overlap_graph(voxels, threshold=args.threshold)
    print("reference views:", len(views))
    print("overlap edges:", graph.number_of_edges())
    print("selected IDs:", dominating_views(graph))


if __name__ == "__main__":
    main()
