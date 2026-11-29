#!/usr/bin/env python3
"""Create RGB-only inputs and separate area annotations from completed captures."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.research.localization import area_label


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for split in ("reference", "validation", "query"):
        p.add_argument("--" + split, type=Path, required=True)
    p.add_argument("--areas", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    areas = json.loads(a.areas.read_text())["areas"]
    seen = {}
    report = {}
    for split in ("reference", "validation", "query"):
        capture = getattr(a, split).resolve()
        rows = json.loads((capture / "observations.json").read_text())
        sensors = []
        labels = {}
        quality = []
        for row in rows:
            image = capture / row["rgb"]
            checksum = hash_file(image)
            if checksum in seen:
                raise ValueError(
                    "Duplicate RGB across/within splits: "
                    + str((seen[checksum], row["id"]))
                )
            if checksum != row["sha256"]["rgb.png"]:
                raise ValueError("RGB checksum mismatch")
            seen[checksum] = row["id"]
            sensors.append({"id": row["id"], "rgb": str(image), "sha256": checksum})
            truth = json.loads(
                (capture / "evaluation" / (row["id"] + ".json")).read_text()
            )
            x, y = truth["actual_xyz_rpy"][:2]
            labels[row["id"]] = area_label(x, y, areas)
            quality.append(
                {
                    k: row[k]
                    for k in (
                        "id",
                        "valid_depth_fraction",
                        "near_depth_fraction",
                        "rgb_std",
                    )
                }
            )
        write_json(a.output / (split + "-rgb.json"), sensors)
        write_json(a.output / (split + "-labels.json"), labels)
        report[split] = {
            "capture": str(capture),
            "count": len(rows),
            "quality": quality,
            "camera_sha256": hash_file(capture / "camera.json"),
        }
    write_json(
        a.output / "split-audit.json",
        {
            "splits": report,
            "duplicate_rgb": 0,
            "area_sha256": hash_file(a.areas),
            "query_truth_for_evaluation_only": True,
        },
    )


if __name__ == "__main__":
    main()
