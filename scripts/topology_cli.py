"""Validate a physical navigation graph and optionally compute a route.

python scripts/topology_cli.py --map examples/topology_demo/map.json \
    --references examples/topology_demo/references.csv --start room_a --goal room_b
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.topology import MapFormatError, NoRouteError, TopologicalMap, load_references


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path, help="JSON map, schema_version=1")
    parser.add_argument("--references", type=Path, help="reference CSV metadata")
    parser.add_argument("--check-images", action="store_true", help="verify image files exist")
    parser.add_argument("--start", help="known start node; not inferred from an image")
    parser.add_argument("--goal", help="destination node")
    args = parser.parse_args()
    if bool(args.start) != bool(args.goal):
        parser.error("--start and --goal must be used together")
    if args.check_images and args.references is None:
        parser.error("--check-images requires --references")
    try:
        graph = TopologicalMap.from_file(args.map)
        print(f"Map OK: {len(graph.nodes)} nodes, {len(graph.edges)} physical edges")
        if args.references is not None:
            refs = load_references(args.references, graph, check_images=args.check_images)
            counts = Counter(ref.node_id for ref in refs)
            print(f"References OK: {len(refs)} records from {len(counts)} nodes")
            print("By node: " + ", ".join(f"{n}={counts[n]}" for n in sorted(graph.nodes)))
        if args.start:
            route = graph.shortest_path(args.start, args.goal)
            print("Route: " + " -> ".join(route.node_ids))
            print(f"Total cost: {route.total_cost:g}")
    except (OSError, ValueError, KeyError, NoRouteError, MapFormatError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())