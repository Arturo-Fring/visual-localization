"""Prepare sensor-only sequences and separate evaluation annotations from exports."""

from __future__ import annotations

import bisect
import csv
import json
from pathlib import Path

from uirs.methods.topological_fusion import odometry_travel
from uirs.research.lab import hash_file
from uirs.research.localization import area_label


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def prepare_sequence(capture: Path, areas: list[dict]) -> tuple[dict, dict]:
    """GT labels are returned separately; only reference labels belong in a map.

    Clip by the controller's start/end timestamps to exclude stationary recording
    padding. This trim uses experiment timing, never pose or recognition quality.
    No query images or GT are used to create place bounds or physical edges.
    """
    status = json.loads((capture / "status.json").read_text())
    if status["status"] != "passed":
        raise ValueError("Require a successfully completed capture")
    session = Path(status["session"])
    motion = json.loads((capture / "motion-evaluation-only.json").read_text())
    start, end = motion[0]["stamp"], motion[-1]["stamp"]
    odometry = read_rows(session / "derived/odom.csv")
    truth = read_rows(session / "evaluation/ground_truth.csv")
    truth_times = [float(row["stamp"]) for row in truth]
    frames, labels = [], []
    previous = None
    for row in read_rows(session / "derived/frames.csv"):
        stamp = float(row["stamp"])
        if not start <= stamp <= end:
            continue
        index = bisect.bisect_left(truth_times, stamp)
        candidates = [truth[k] for k in (index - 1, index) if 0 <= k < len(truth)]
        gt = min(candidates, key=lambda item: abs(float(item["stamp"]) - stamp))
        if abs(float(gt["stamp"]) - stamp) > 0.25:
            raise ValueError("Missing synchronized evaluation pose")
        image = session / row["image_path"]
        frame_id = f"{session.name}:{len(frames):05d}"
        frames.append(
            {
                "id": frame_id,
                "stamp": stamp,
                "rgb": str(image),
                "rgb_sha256": hash_file(image),
                "odom_distance_m": (
                    0.0
                    if previous is None
                    else odometry_travel(odometry, previous, stamp)
                ),
            }
        )
        labels.append(
            {
                "id": frame_id,
                "stamp": stamp,
                "x": float(gt["x"]),
                "y": float(gt["y"]),
                "yaw": float(gt["yaw"]),
                "place": area_label(float(gt["x"]), float(gt["y"]), areas),
            }
        )
        previous = stamp
    if not frames:
        raise ValueError("No frames during route")
    return (
        {
            "schema_version": 1,
            "session": str(session),
            "frames": frames,
            "inputs": "RGB and wheel odometry only",
            "camera_info": str(session / "derived/camera_info.json"),
        },
        {
            "schema_version": 1,
            "labels": labels,
            "source": str(session / "evaluation/ground_truth.csv"),
            "source_sha256": hash_file(session / "evaluation/ground_truth.csv"),
        },
    )


def navigation_map(topology: dict):
    """Adapt observed physical transitions to the existing routing component."""
    from uirs.topology import TopologicalMap
    edges = []
    for edge in topology['physical_edges']:
        if edge['traversal_status'] != 'observed_both_directions':
            raise ValueError('Navigation requires observed physical transition evidence')
        edges.append({**edge, 'cost': edge['length_m']})
    return TopologicalMap(topology['areas'], edges)
