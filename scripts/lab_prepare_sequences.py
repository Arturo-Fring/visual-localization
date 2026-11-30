#!/usr/bin/env python3
"""Create disjoint sensor indexes, map observations and separate GT annotations."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.research.sequences import prepare_sequence, navigation_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture",
        action="append",
        required=True,
        help="reference|validation|query=CAPTURE",
    )
    parser.add_argument(
        "--topology",
        type=Path,
        default=ROOT / "configs/scenarios/house-topology-v1.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    captures = dict(item.split("=", 1) for item in args.capture)
    if set(captures) != {"reference", "validation", "query"}:
        raise ValueError("Exactly three independent captures required")
    if len(set(captures.values())) != 3:
        raise ValueError("Captures must be distinct")
    topology = json.loads(args.topology.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    seen = set()
    annotations = {}
    for split, capture in captures.items():
        sensors, truth = prepare_sequence(Path(capture), topology["areas"])
        hashes = {frame["rgb_sha256"] for frame in sensors["frames"]}
        if hashes & seen:
            raise ValueError("Exact image duplication across independent sessions")
        seen |= hashes
        write_json(args.output / f"{split}.json", sensors)
        write_json(args.output / f"evaluation/{split}.json", truth)
        annotations[split] = truth
        if split == "reference":
            labels = {row["id"]: row["place"] for row in truth["labels"]}
            topology["observations"] = [
                {**frame, "place": labels[frame["id"]]} for frame in sensors["frames"]
            ]
    for edge in topology["physical_edges"]:
        evidence = []
        for split, truth in annotations.items():
            # Ref/validation only certify physical-map traversal, not held-out query.
            if split == "query":
                continue
            for a, b in zip(truth["labels"], truth["labels"][1:]):
                if {a["place"], b["place"]} == {edge["source"], edge["target"]}:
                    evidence.append(
                        {
                            "split": split,
                            "from": a["id"],
                            "to": b["id"],
                            "direction": [a["place"], b["place"]],
                        }
                    )
        directions = {tuple(row["direction"]) for row in evidence}
        required = {(edge["source"], edge["target"]), (edge["target"], edge["source"])}
        if not required <= directions:
            raise ValueError(f"Physical transition lacks traversal evidence: {edge}")
        edge["traversal_status"] = "observed_both_directions"
        edge["traversal_evidence"] = evidence
    topology["source_topology_sha256"] = hash_file(args.topology)
    write_json(args.output / "map.json", topology)
    graph = navigation_map(topology)
    write_json(args.output / "physical-navigation.json", {
        "schema_version": 1, "nodes": list(graph.nodes.values()), "edges": graph.edges,
        "map_sha256": hash_file(args.output / "map.json"),
        "route_examples": [{"start": start, "goal": goal,
                            "nodes": list(graph.shortest_path(start, goal).node_ids),
                            "cost_m": graph.shortest_path(start, goal).total_cost}
                           for start, goal in [("west", "kitchen"), ("kitchen", "west")]],
    })
    write_json(
        args.output / "manifest.json",
        {
            "schema_version": 1,
            "captures": captures,
            "indexes": {
                split: {
                    "sensor_sha256": hash_file(args.output / f"{split}.json"),
                    "evaluation_sha256": hash_file(
                        args.output / f"evaluation/{split}.json"
                    ),
                    "frames": len(truth["labels"]),
                }
                for split, truth in annotations.items()
            },
            "map_sha256": hash_file(args.output / "map.json"),
            "limitations": [
                "same static scene and route corridor; session-disjoint, not environment-disjoint",
                "GT controller is privileged experiment machinery, not a localization method",
                "map bounds are route-conditioned place labels, not full-room free-space polygons",
            ],
        },
    )
    print(
        json.dumps(
            {split: len(truth["labels"]) for split, truth in annotations.items()}
        )
    )


if __name__ == "__main__":
    main()
