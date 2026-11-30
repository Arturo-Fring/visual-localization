#!/usr/bin/env python3
"""Evaluate and plot observation edges without feeding GT to reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.research.lab import write_json
from uirs.research.rgbd import relative_transform, pose_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    graph = json.loads(args.graph.read_text())
    truth = {
        node["id"]: np.asarray(json.loads(
            (args.capture / "evaluation" / (node["id"] + ".json")).read_text()
        )["T_world_optical"])
        for node in graph["nodes"]
    }
    evaluated = []
    for edge in graph["edges"]:
        if edge.get("status") != "estimated":
            continue
        actual = relative_transform(truth[edge["source"]], truth[edge["target"]])
        predicted = np.asarray(edge["T_second_first"])
        rotation = pose_errors(predicted, actual)["rotation_error_deg"]
        a, b = predicted[:3, 3], actual[:3, 3]
        direction = float(np.degrees(np.arccos(np.clip(
            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1
        ))))
        evaluated.append({"source": edge["source"], "target": edge["target"],
                          "matches": edge["matches"], "inliers": edge["inliers"],
                          "rotation_error_deg": rotation,
                          "translation_direction_error_deg": direction})
    summary = {
        "pairs": len(graph["edges"]), "estimated": len(evaluated),
        "median_rotation_error_deg": float(np.median([e["rotation_error_deg"] for e in evaluated])),
        "median_direction_error_deg": float(np.median([e["translation_direction_error_deg"] for e in evaluated])),
        "median_inliers": float(np.median([e["inliers"] for e in evaluated])),
        "protocol": "GT loaded only after RGB-only pose-edge graph was saved; direction has unknown scale",
        "edges": evaluated,
    }
    write_json(args.output / "evaluation.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    positions = {key: value[:2, 3] for key, value in truth.items()}
    for edge in evaluated:
        a, b = positions[edge["source"]], positions[edge["target"]]
        axes[0].plot([a[0], b[0]], [a[1], b[1]], color="tab:gray", alpha=.13)
    for ident, value in truth.items():
        x, y = value[:2, 3]
        color = "tab:blue" if "_h0_" in ident else "tab:orange"
        axes[0].scatter([x], [y], c=color, s=22)
        axes[0].arrow(x, y, value[0, 2] * .06, value[1, 2] * .06,
                      color=color, head_width=.015, length_includes_head=True)
    axes[0].set(title="FreeCamera positions and PoseLib edges", xlabel="world x (m)",
                ylabel="world y (m)")
    axes[0].set_aspect("equal")
    axes[1].scatter([e["inliers"] for e in evaluated],
                    [e["translation_direction_error_deg"] for e in evaluated],
                    c=[e["rotation_error_deg"] for e in evaluated], cmap="viridis")
    axes[1].set(title="Pose-edge quality (color: rotation error)",
                xlabel="RANSAC inliers", ylabel="translation direction error (deg)")
    fig.tight_layout()
    fig.savefig(args.output / "geometric-graph.png", dpi=160)
    plt.close(fig)
    print(json.dumps({key: value for key, value in summary.items() if key != "edges"}))


if __name__ == "__main__":
    main()
