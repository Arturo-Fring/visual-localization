#!/usr/bin/env python3
"""Построить калиброванный RGB-граф поз по заданному списку пар.

Список пар задаёт экспериментальную выборку, но не карту проходимости.
Этот Workflow не получает глубину и истинные позы.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.workflows.pose_pair_graph import build_pose_pair_graph
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.rgb.read_text())
    pairs = json.loads(args.pairs.read_text())
    camera = json.loads(args.camera.read_text())
    graph = build_pose_pair_graph(rows, camera, pairs)
    graph["input_sha256"] = {name: hash_file(path) for name, path in
                             (("rgb", args.rgb), ("camera", args.camera), ("pairs", args.pairs))}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "pose-edge-graph.json", graph)
    print(json.dumps({"nodes": len(rows), "pairs": len(pairs),
                      "estimated": sum(e["status"] == "estimated" for e in graph["edges"])}))


if __name__ == "__main__":
    main()
