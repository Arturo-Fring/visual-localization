#!/usr/bin/env python3
"""Показать слои сохранённой карты без чтения изображений и GT."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uirs.research.layered_map import LayeredMap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / ".lab/datasets/house-sequences-v1/layered-map.json")
    args = parser.parse_args()
    layered = LayeredMap.load(args.manifest)
    print("Места:", ", ".join(layered.place_ids))
    print("Наблюдения:", len(layered.observations))
    print("Физические рёбра:", len(layered.physical_edges))
    print("Визуальные графы:", ", ".join(layered.visual_graphs))
    print("Геометрические графы:", ", ".join(layered.geometric_graphs))


if __name__ == "__main__":
    main()
