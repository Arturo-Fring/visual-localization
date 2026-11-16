"""Inspect mixed place representations. Does not run localization or Gazebo.

python scripts/inspect_place_memory.py \\
  --map examples/topology_demo/map.json \\
  --materials examples/place_memory_demo/materials.json \\
  --recording examples/place_memory_demo/recording.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.workflows.inspect_place_memory import inspect_place_memory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args()
    try:
        report = inspect_place_memory(
            args.map, args.materials,
            recording_file=args.recording, check_files=args.check_files,
        )
    except (ValueError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
