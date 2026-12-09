#!/usr/bin/env python3
"""Разделить RGB виртуального youBot и оценочную траекторию двух проходов."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from uirs.research.lab import hash_file, write_json


def nearest_motion(stamp: float, samples: list[dict], tolerance_s: float = .5) -> dict | None:
    """Сопоставить время RGB ближайшему GT-образцу только для оценки.

    При разрыве больше tolerance_s метка отсутствует. Время в секундах
    общей шкалы записи; интерполяция позы не выполняется.
    """
    times = np.asarray([row["stamp"] for row in samples], dtype=float)
    index = int(np.searchsorted(times, stamp))
    choices = [i for i in (index - 1, index) if 0 <= i < len(samples)]
    if not choices:
        return None
    nearest = min(choices, key=lambda i: abs(times[i] - stamp))
    return samples[nearest] if abs(times[nearest] - stamp) <= tolerance_s else None


def place_label(sample: dict, route: dict, radius_m: float = .6) -> str:
    """Назначить физический узел в радиусе 0,6 м, иначе ориентированное ребро.

    Это GT-разметка для оценки, не выход RGB-локализатора. Номер сегмента
    определяет направленное ребро; перестановка A→B и B→A запрещена.
    """
    xy = np.array([sample["x"], sample["y"]], dtype=float)
    waypoints = np.asarray(route["waypoints"], dtype=float)
    distances = np.linalg.norm(waypoints[:, :2] - xy, axis=1)
    nearest = int(distances.argmin())
    if distances[nearest] <= radius_m:
        return route["node_ids"][nearest]
    segment = int(sample["segment"])
    return f"edge:{route['node_ids'][segment-1]}->{route['node_ids'][segment]}"


def prepare_role(job: str, role: str, destination: Path) -> dict:
    """Сохранить sensor index отдельно от GT; полный bag не копировать."""
    attempts = sorted((ROOT / ".lab/queue" / job).glob("attempt-*/capture"))
    if not attempts:
        raise FileNotFoundError(job)
    capture = attempts[-1]
    status = json.loads((capture / "status.json").read_text())
    if status["status"] != "passed":
        raise ValueError(f"Неуспешная запись {job}")
    config = json.loads((capture / "config.json").read_text())
    route = json.loads(Path(config["certificate"]).read_text())["routes"][config["route_id"]]
    session = capture / "recordings" / config["run_id"]
    motion = json.loads((capture / "motion-evaluation-only.json").read_text())
    with (session / "derived/frames.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    sensors, evaluation = [], []
    for index, row in enumerate(frames):
        identifier = f"{role}_{index:06d}"
        stamp = float(row["stamp"])
        path = (session / row["image_path"]).resolve()
        sensors.append({"id": identifier, "rgb": str(path),
                        "rgb_sha256": hash_file(path), "stamp_s": stamp})
        sample = nearest_motion(stamp, motion)
        evaluation.append({"id": identifier, "stamp_s": stamp,
                           "place": place_label(sample, route) if sample else None,
                           "xy_m": [sample["x"], sample["y"]] if sample else None})
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "evaluation").mkdir(exist_ok=True)
    write_json(destination / f"{role}.json", {"schema_version": 1,
               "sensor_input": "RGB + timestamp only", "frames": sensors})
    write_json(destination / "evaluation" / f"{role}.json", {"schema_version": 1,
               "labels": evaluation, "use": "evaluation only; not encoder input"})
    return {"role": role, "frames": len(frames),
            "labeled": sum(row["place"] is not None for row in evaluation),
            "node_labeled": sum(row["place"] in route["node_ids"] for row in evaluation)}


if __name__ == "__main__":
    target = ROOT / ".lab/datasets/loop-house-v1"
    for job, role in (("loop-house-route-pilot", "route_forward"),
                      ("loop-house-route-pilot-reverse", "route_reverse")):
        print(prepare_role(job, role, target))
