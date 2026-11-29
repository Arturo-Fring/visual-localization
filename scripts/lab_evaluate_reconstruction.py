#!/usr/bin/env python3
"""Evaluate saved estimates with one orientation anchor and one scale per component."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json, hash_file
from uirs.research.rgbd import pose_errors


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--estimates", type=Path, nargs="+", required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    expected = [r["id"] for r in json.loads(a.rgb.read_text())]
    truth = {
        i: np.asarray(
            json.loads((a.capture / "evaluation" / (i + ".json")).read_text())[
                "T_world_optical"
            ]
        )
        for i in expected
    }
    summaries = []
    for file in a.estimates:
        estimate = json.loads(file.read_text())
        poses = estimate["poses"]
        errors = []
        scales = {}
        for component in sorted({n["component"] for n in poses.values()}):
            ids = sorted(i for i, n in poses.items() if n["component"] == component)
            root = ids[0]
            origin = np.asarray(poses[root]["T_map_camera"])
            predicted = {
                i: np.linalg.inv(origin) @ np.asarray(poses[i]["T_map_camera"])
                for i in ids
            }
            actual = {i: np.linalg.inv(truth[root]) @ truth[i] for i in ids}
            denominator = sum(float(p[:3, 3] @ p[:3, 3]) for p in predicted.values())
            numerator = sum(float(predicted[i][:3, 3] @ actual[i][:3, 3]) for i in ids)
            scale = max(0, numerator / denominator) if denominator > 1e-12 else None
            scales[component] = scale
            for i in ids[1:]:
                raw = pose_errors(predicted[i], actual[i])
                scaled = predicted[i].copy()
                if scale is not None:
                    scaled[:3, 3] *= scale
                errors.append(
                    {
                        "id": i,
                        "raw_position_units_vs_m": raw["translation_error_m"],
                        "rotation_deg": raw["rotation_error_deg"],
                        "scale_aligned_position_m": pose_errors(scaled, actual[i])[
                            "translation_error_m"
                        ]
                        if scale is not None
                        else None,
                    }
                )
        summaries.append(
            {
                "method": estimate["method"],
                "registered": len(poses),
                "input": len(expected),
                "components": len(scales),
                "evaluation_scales": scales,
                "median_rotation_deg": float(
                    np.median([e["rotation_deg"] for e in errors])
                )
                if errors
                else None,
                "median_scaled_position_m": float(
                    np.median(
                        [
                            e["scale_aligned_position_m"]
                            for e in errors
                            if e["scale_aligned_position_m"] is not None
                        ]
                    )
                )
                if errors
                else None,
                "errors": errors,
                "estimates_sha256": hash_file(file),
                "calibration": estimate["calibration"],
                "optimization": estimate["optimization"],
            }
        )
    write_json(
        a.output / "evaluation.json",
        {
            "results": summaries,
            "protocol": "Fixed root rotation and translation, one positive least-squares scale per component using evaluation GT. Roots excluded. Scale-aligned errors are not metric-scale accuracy. Registration coverage reported; failed images not hidden.",
        },
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
