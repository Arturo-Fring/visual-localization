#!/usr/bin/env python3
"""Выровнять центры реконструкции по GT и отдельно проверить полные позы."""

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
from uirs.research.sim3_alignment import align_centers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ids = [row["id"] for row in json.loads(args.rgb.read_text())]
    estimates = json.loads(args.estimates.read_text())
    registered = [ident for ident in ids if ident in estimates["poses"]]
    predicted = [np.asarray(estimates["poses"][ident]["T_map_camera"]) for ident in registered]
    truth = [np.asarray(json.loads(
        (args.capture / "evaluation" / (ident + ".json")).read_text()
    )["T_world_optical"]) for ident in registered]
    fit = align_centers(np.array([p[:3, 3] for p in predicted]),
                        np.array([t[:3, 3] for t in truth]))
    errors = []
    for ident, pose, actual, center in zip(registered, predicted, truth, fit["aligned"]):
        aligned_rotation = fit["rotation"] @ pose[:3, :3]
        difference = actual[:3, :3].T @ aligned_rotation
        angle = float(np.degrees(np.arccos(np.clip((np.trace(difference) - 1) / 2, -1, 1))))
        errors.append({"id": ident,
                       "center_error_m": float(np.linalg.norm(center - actual[:3, 3])),
                       "orientation_error_deg": angle})
    write_json(args.output / "evaluation.json", {
        "method": estimates["method"], "registered": len(registered), "input": len(ids),
        "alignment_scale": fit["scale"],
        "median_center_error_m": float(np.median([e["center_error_m"] for e in errors])),
        "median_orientation_error_deg": float(np.median([e["orientation_error_deg"] for e in errors])),
        "errors": errors,
        "protocol": "One proper Sim(3) fitted to GT centers after RGB-only reconstruction; orientation checked under same rotation. GT not a method input.",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    true_xy = np.array([p[:2, 3] for p in truth])
    fit_xy = fit["aligned"][:, :2]
    for actual, predicted_xy in zip(true_xy, fit_xy):
        axes[0].plot([actual[0], predicted_xy[0]], [actual[1], predicted_xy[1]],
                     color="gray", alpha=.3, lw=.7)
    axes[0].scatter(true_xy[:, 0], true_xy[:, 1], label="GT centers", s=20)
    axes[0].scatter(fit_xy[:, 0], fit_xy[:, 1], label="Sim(3)-aligned centers", s=20)
    axes[0].set(title="Camera centers on house plan", xlabel="world x (m)", ylabel="world y (m)")
    axes[0].set_aspect("equal")
    axes[0].legend()
    axes[1].scatter([e["center_error_m"] for e in errors],
                    [e["orientation_error_deg"] for e in errors])
    axes[1].set(title="Full-pose consistency after center alignment",
                xlabel="center error (m)", ylabel="orientation error (deg)")
    fig.tight_layout()
    fig.savefig(args.output / "aligned-poses.png", dpi=160)
    plt.close(fig)
    print((args.output / "evaluation.json").read_text())


if __name__ == "__main__":
    main()
