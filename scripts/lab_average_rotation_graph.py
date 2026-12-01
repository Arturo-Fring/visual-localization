#!/usr/bin/env python3
"""Согласовать вращения RGB-графа; истинные позы алгоритму не нужны."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial.transform import Rotation

from uirs.methods.rotation_graph import average_rotations
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    graph = json.loads(args.graph.read_text())
    names = [node["id"] for node in graph["nodes"]]
    if len(set(names)) != len(names):
        raise ValueError("Повторяющиеся ID наблюдений")
    indices = {name: index for index, name in enumerate(names)}
    edges = [
        (indices[edge["source"]], indices[edge["target"]],
         np.asarray(edge["T_second_first"], dtype=float)[:3, :3])
        for edge in graph["edges"] if edge.get("status") == "estimated"
    ]
    rotations = average_rotations(len(names), edges)
    errors = [float(np.degrees(Rotation.from_matrix(
        matrix.T @ rotations[target].T @ rotations[source]
    ).magnitude())) for source, target, matrix in edges]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "rotation-graph.json", {
        "schema_version": 1,
        "source_graph": str(args.graph),
        "source_graph_sha256": hash_file(args.graph),
        "anchor": names[0],
        "convention": "R_common_camera, first camera is identity",
        "nodes": [{"id": name, "R_common_camera": matrix.tolist()}
                  for name, matrix in zip(names, rotations)],
        "edges_used": len(edges),
        "median_edge_residual_deg": float(np.median(errors)),
        "max_edge_residual_deg": float(np.max(errors)),
    })


if __name__ == "__main__":
    main()
