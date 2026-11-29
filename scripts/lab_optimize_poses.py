#!/usr/bin/env python3
"""Compare RGB-D forest and robust pose graph; evaluate after saving both models."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.pose_map import integrate_pose_forest
from uirs.research.pose_optimization import optimize_pose_graph
from uirs.research.rgbd import pose_errors
from uirs.research.lab import write_json, hash_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("estimates", "capture", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    records = json.loads(a.estimates.read_text())
    maps = {}
    for method in sorted({r["method"] for r in records}):
        ids = sorted(
            {
                r[k]
                for r in records
                if r["method"] == method
                for k in ("first", "second")
            }
        )
        edges = [
            r
            for r in records
            if r["method"] == method
            and r["sensor_mode"] == "rgbd"
            and r["status"] == "estimated"
            and r["inliers"] >= 12
        ]
        for optimizer in ("forest", "pgo"):
            model = (
                integrate_pose_forest if optimizer == "forest" else optimize_pose_graph
            )(ids, edges)
            maps[method + "-" + optimizer] = model
            write_json(a.output / (method + "-" + optimizer + "-no-GT.json"), model)
    results = []
    for name, model in maps.items():
        truth = {
            i: np.array(
                json.loads((a.capture / "evaluation" / (i + ".json")).read_text())[
                    "T_world_optical"
                ]
            )
            for i in model["nodes"]
        }
        errors = []
        for i, node in model["nodes"].items():
            if i == node["component"]:
                continue
            estimated = truth[node["component"]] @ np.array(node["T_component_camera"])
            errors.append({"id": i, **pose_errors(estimated, truth[i])})
        results.append(
            {
                "method": name,
                "components": model["components"],
                "edges": len(model["edges"]),
                "evaluated": len(errors),
                "median_position_m": float(
                    np.median([e["translation_error_m"] for e in errors])
                )
                if errors
                else None,
                "median_rotation_deg": float(
                    np.median([e["rotation_error_deg"] for e in errors])
                )
                if errors
                else None,
                "errors": errors,
                "converged": model.get("converged"),
                "initial_residual": model.get("initial_squared_residual"),
                "final_residual": model.get("final_squared_residual"),
            }
        )
    write_json(
        a.output / "evaluation.json",
        {
            "results": results,
            "estimates_sha256": hash_file(a.estimates),
            "sensor_mode": "RGB-D",
            "edge_minimum_inliers": 12,
            "protocol": "one evaluation anchor per connected component; roots excluded; same edges for forest and PGO",
        },
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
