#!/usr/bin/env python3
"""Build separate metric pose maps from each matcher, then evaluate anchored drift."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.pose_map import integrate_pose_forest
from uirs.research.rgbd import pose_errors
from uirs.research.lab import write_json


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--estimates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ids = [
        v["id"] for v in json.loads((args.capture / "observations.json").read_text())
    ]
    estimates = json.loads(args.estimates.read_text())
    summaries = []
    for method in sorted({r["method"] for r in estimates}):
        edges = [
            r
            for r in estimates
            if r["method"] == method
            and r["sensor_mode"] == "rgbd"
            and r["status"] == "estimated"
        ]
        model = integrate_pose_forest(ids, edges)
        write_json(args.output / (method + "-map-no-GT.json"), model)
        # Anchor each component once for evaluation; no per-node fitting/alignment.
        truth = {
            i: np.asarray(
                json.loads((args.capture / "evaluation" / (i + ".json")).read_text())[
                    "T_world_optical"
                ]
            )
            for i in ids
        }
        errors = []
        for i, node in model["nodes"].items():
            if i == node["component"]:
                continue  # anchoring nodes have zero error by definition
            world_pose = truth[node["component"]] @ np.asarray(
                node["T_component_camera"]
            )
            errors.append({"id": i, **pose_errors(world_pose, truth[i])})
        summary = {
            "method": method,
            "components": model["components"],
            "poses": len(model["nodes"]),
            "evaluated_non_anchor_poses": len(errors),
            "median_position_drift_m": float(
                np.median([e["translation_error_m"] for e in errors])
            )
            if errors
            else None,
            "median_rotation_drift_deg": float(
                np.median([e["rotation_error_deg"] for e in errors])
            )
            if errors
            else None,
            "errors": errors,
        }
        summaries.append(summary)
    write_json(
        args.output / "pose-map-evaluation.json",
        {
            "results": summaries,
            "protocol": "RGB-D pair estimates; spanning forest; one GT anchor per component only at evaluation; roots excluded from metrics; no bundle adjustment",
        },
    )
    print(
        json.dumps(
            [{k: v for k, v in s.items() if k != "errors"} for s in summaries], indent=2
        )
    )


if __name__ == "__main__":
    main()
