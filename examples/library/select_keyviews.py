#!/usr/bin/env python3
"""Отобрать кадры по сохранённому графу совместных 3D-точек."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uirs.research.keyviews import greedy_cover


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "docs/lab_evidence/2026-12-01/dense-geometry/covisibility.json")
    parser.add_argument("--budget", type=int, default=4)
    args = parser.parse_args()
    graph = json.loads(args.graph.read_text())
    neighbors = {node["id"]: set() for node in graph["nodes"]}
    for edge in graph["edges"]:
        neighbors[edge["source"]].add(edge["target"])
        neighbors[edge["target"]].add(edge["source"])
    selected, covered = greedy_cover(neighbors, args.budget)
    print("Выбраны:", ", ".join(selected))
    print("Покрыто наблюдений:", len(covered), "из", len(neighbors))
    print("Это покрытие графа, не вероятность локализации и не маршрут робота.")


if __name__ == "__main__":
    main()
