#!/usr/bin/env python3
"""Сравнить временной и жадный отбор Keyviews по оценённой совместной видимости."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.keyviews import greedy_cover
from uirs.research.lab import hash_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument(
        "--estimates",
        type=Path,
        required=True,
        help="estimates-no-GT.json, not evaluation.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    observations = json.loads(args.observations.read_text())
    ids = [v["id"] for v in observations]
    if not 1 <= args.budget <= len(ids):
        raise ValueError("Budget must be 1..number of observations")
    estimates = json.loads(args.estimates.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for method in sorted({r["method"] for r in estimates}):
        graph = {i: set() for i in ids}
        for row in estimates:
            if (
                row["method"] == method
                and row["sensor_mode"] == "rgb"
                and row["status"] == "estimated"
                and row["inliers"] >= 12
            ):
                graph[row["first"]].add(row["second"])
                graph[row["second"]].add(row["first"])
        selected, covered = greedy_cover(graph, args.budget)
        indices = (
            sorted(
                {
                    round(i * (len(ids) - 1) / (args.budget - 1))
                    for i in range(args.budget)
                }
            )
            if args.budget > 1
            else [len(ids) // 2]
        )
        temporal = [ids[i] for i in indices]
        temporal_covered = set().union(*({v} | graph[v] for v in temporal))
        results.append(
            {
                "matching_method": method,
                "nodes": len(ids),
                "edges": sum(map(len, graph.values())) // 2,
                "budget": args.budget,
                "greedy_selected": selected,
                "greedy_covered": len(covered),
                "temporal_selected": temporal,
                "temporal_covered": len(temporal_covered),
                "adjacency": {k: sorted(v) for k, v in graph.items()},
            }
        )
    write_json(
        args.output / "keyviews.json",
        {
            "results": results,
            "GT_used": False,
            "observations_sha256": hash_file(args.observations),
            "estimates_sha256": hash_file(args.estimates),
            "edge_rule": "RGB relative pose estimated with at least12 inliers; only predetermined pair candidates",
            "interpretation": "View/covisibility graph proxy; NOT physical navigation graph, NOT held-out localization accuracy",
        },
    )
    print(
        json.dumps(
            [{k: v for k, v in r.items() if k != "adjacency"} for r in results],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
