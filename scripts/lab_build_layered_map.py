#!/usr/bin/env python3
"""Build a reference-only layered map from existing Small House artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json
from uirs.research.layered_map import LayeredMap, write_reference_observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = ROOT / ".lab/datasets/house-sequences-v1"
    parser.add_argument("--map", type=Path, default=dataset / "map.json")
    parser.add_argument("--reference", type=Path, default=dataset / "reference.json")
    parser.add_argument("--labels", type=Path, default=dataset / "evaluation/reference.json")
    parser.add_argument("--visual", type=Path, default=ROOT / ".lab/results/house-sequence-eigenplaces-v1/all-visual0.90-graphs.json")
    parser.add_argument("--output", type=Path, default=dataset / "layered-map.json")
    args = parser.parse_args()
    if args.output.parent.resolve() != args.map.parent.resolve():
        parser.error("Output must be beside the source map so layers remain relative")
    source = json.loads(args.map.read_text())
    reference = json.loads(args.reference.read_text())
    labels = json.loads(args.labels.read_text())
    graph = json.loads(args.visual.read_text())
    observations_path = args.output.with_name("reference-map-observations.json")
    visual_path = args.output.with_name("reference-visual-eigenplaces.json")
    write_reference_observations(reference["frames"], labels["labels"], observations_path)
    write_json(visual_path, {"schema_version": 1, "nodes": graph["nodes"],
                             "visual_adjacency": graph["visual_adjacency"],
                             "visual_threshold": graph["visual_threshold"],
                             "source_sha256": hash_file(args.visual)})
    write_json(args.output, {"schema_version": 1, "layers": {
        "places": args.map.name, "physical": args.map.name,
        "observations": observations_path.name, "visual": visual_path.name},
        "provenance": {"reference_sha256": hash_file(args.reference),
                       "reference_labels_sha256": hash_file(args.labels),
                       "physical_map_sha256": hash_file(args.map),
                       "visual_source_sha256": hash_file(args.visual)},
        "semantics": "reference labels author map; query/evaluation unavailable to localizer"})
    loaded = LayeredMap.load(args.output)
    print(json.dumps({"manifest": str(args.output), "places": loaded.place_ids,
                      "reference_observations": len(loaded.observations),
                      "physical_edges": len(loaded.physical_edges),
                      "visual_edges": sum(x > 0 for row in loaded.visual_adjacency or () for x in row) // 2}))


if __name__ == "__main__":
    main()
