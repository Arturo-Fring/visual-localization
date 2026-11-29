#!/usr/bin/env python3
"""Compare RGB essential-pose and RGB-D PnP; GT is read only after estimation."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.research.rgbd import backproject_pixels, relative_transform, pose_errors


def estimate_pair(points0, points1, k, width: int, height: int, depth=None) -> dict:
    """Both estimates map camera0 optical coordinates into camera1 coordinates.

    RGB solves the calibrated essential matrix with LO-RANSAC, scale unknown.
    RGB-D backprojects measured depth0 and solves 3D-to-2D PnP with LO-RANSAC
    and nonlinear refinement. Neither path receives a world pose.
    """
    import numpy as np
    import pycolmap

    start = time.monotonic()
    if depth is None:
        if len(points0) < 8:
            return {"status": "insufficient_matches", "input_matches": len(points0)}
        rays = []
        for pixels in (points0, points1):
            homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
            directions = homogeneous @ np.linalg.inv(k).T
            rays.append(directions / np.linalg.norm(directions, axis=1, keepdims=True))
        options = pycolmap.RANSACOptions()
        options.max_error = 2 / float((k[0, 0] + k[1, 1]) / 2)
        options.random_seed = 42
        options.max_num_trials = 10000
        result = pycolmap.estimate_relative_pose(*rays, options)
        key = "cam2_from_cam1"
        count = len(points0)
    else:
        points3d, mask = backproject_pixels(points0, depth, k)
        count = len(points3d)
        if count < 6:
            return {"status": "insufficient_valid_depth", "input_matches": count}
        camera = pycolmap.Camera(
            model="PINHOLE",
            width=width,
            height=height,
            params=[k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
        )
        options = pycolmap.AbsolutePoseEstimationOptions()
        options.ransac.max_error = 2
        options.ransac.random_seed = 42
        result = pycolmap.estimate_and_refine_absolute_pose(
            points1[mask], points3d, camera, options
        )
        key = "cam_from_world"
    report = {
        "status": "estimated" if result else "estimation_failed",
        "input_matches": count,
        "estimation_seconds": time.monotonic() - start,
    }
    if result:
        matrix = np.eye(4)
        matrix[:3, :] = result[key].matrix()
        report.update(inliers=result["num_inliers"], T_second_first=matrix.tolist())
    return report


def main() -> None:
    import numpy as np
    import pycolmap

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sensor-mode", choices=("rgb", "rgbd", "both"), default="both"
    )
    args = parser.parse_args()
    modes = ("rgb", "rgbd") if args.sensor_mode == "both" else (args.sensor_mode,)
    args.output.mkdir(parents=True, exist_ok=False)
    info = json.loads((args.capture / "camera.json").read_text())
    k = np.asarray(info["K"]).reshape(3, 3)
    observations = {
        v["id"]: v for v in json.loads((args.capture / "observations.json").read_text())
    }
    records = json.loads((args.matches / "matches.json").read_text())
    estimates = []
    for record in records:
        path = args.matches / record["file"]
        if hash_file(path) != record["sha256"]:
            raise ValueError("Matches checksum failed")
        with np.load(path, allow_pickle=False) as data:
            p0, p1 = data["points0"], data["points1"]
        depth = None
        if "rgbd" in modes:
            depth = np.load(
                args.capture / observations[record["first"]]["depth"],
                allow_pickle=False,
            )
        for mode in modes:
            result = estimate_pair(
                p0,
                p1,
                k,
                info["width"],
                info["height"],
                None if mode == "rgb" else depth,
            )
            result.update(
                pair=record["id"],
                first=record["first"],
                second=record["second"],
                method=record["method"],
                sensor_mode=mode,
            )
            estimates.append(result)
            write_json(args.output / "estimates-no-GT.json", estimates)
    # Evaluation-only phase: no GT has been opened before estimates were saved.
    for result in estimates:
        if result["status"] != "estimated":
            continue
        truth = []
        for key in ("first", "second"):
            pose = json.loads(
                (args.capture / "evaluation" / (result[key] + ".json")).read_text()
            )
            truth.append(np.asarray(pose["T_world_optical"]))
        relative = relative_transform(*truth)
        estimate = np.asarray(result["T_second_first"])
        error = pose_errors(estimate, relative)
        result["rotation_error_deg"] = error["rotation_error_deg"]
        if result["sensor_mode"] == "rgbd":
            result["translation_error_m"] = error["translation_error_m"]
        else:
            a, b = estimate[:3, 3], relative[:3, 3]
            result["translation_direction_error_deg"] = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)),
                            -1,
                            1,
                        )
                    )
                )
            )
    summaries = []
    for method in sorted({r["method"] for r in estimates}):
        for mode in modes:
            subset = [
                r
                for r in estimates
                if r["method"] == method and r["sensor_mode"] == mode
            ]
            passed = [r for r in subset if r["status"] == "estimated"]
            summary = {
                "method": method,
                "sensor_mode": mode,
                "pairs": len(subset),
                "estimated": len(passed),
                "failures": len(subset) - len(passed),
            }
            for metric in (
                "rotation_error_deg",
                "translation_error_m",
                "translation_direction_error_deg",
            ):
                values = [r[metric] for r in passed if metric in r]
                if values:
                    summary["median_" + metric] = float(np.median(values))
            summaries.append(summary)
    write_json(
        args.output / "evaluation.json",
        {
            "pycolmap": pycolmap.__version__,
            "seed": 42,
            "results": estimates,
            "summary": summaries,
            "protocol": "Explicit input pair list; no threshold tuning; failures retained; medians conditional on estimation success",
            "inputs": {
                "camera_sha256": hash_file(args.capture / "camera.json"),
                "matches_sha256": hash_file(args.matches / "matches.json"),
            },
            "limitations": "Small controlled simulator pilot; RGB scale unknown, RGB-D has measured depth. No multi-room localization accuracy claim.",
        },
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
