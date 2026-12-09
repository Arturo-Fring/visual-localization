#!/usr/bin/env python3
"""Построить сенсорные индексы Loop House после аудита открытых сессий."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.datasets.loop_house_capture import audit_capture
from uirs.research.lab import write_json


def prepare(captures: dict[str, Path], output: Path) -> dict:
    """Сохранить RGB-пути отдельно от GT и меток для оценки.

    Выход `role.json` предназначен RGB-методам. `evaluation/role.json`
    содержит запланированное место и фактическую позу. Вызов только для
    явно переданных ролей; test нельзя незаметно примешать в reference.
    """
    if not captures or set(captures) - {"reference", "development", "development_reverse",
                                        "development_cross", "calibration", "test"}:
        raise ValueError("Неизвестные роли сессий")
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation").mkdir(exist_ok=True)
    summary = {}
    for role, capture in captures.items():
        config = json.loads((ROOT / "configs/scenarios" /
                             f"loop-house-camera-{role}.json").read_text())
        report = audit_capture(config, capture)
        observed = json.loads((capture / "observations.json").read_text())
        sensor, evaluation = [], []
        for row, view in zip(observed, config["views"]):
            sensor.append({"id": row["id"],
                           "rgb": str((capture / row["rgb"]).resolve()),
                           "rgb_sha256": row["sha256"][Path(row["rgb"]).name]})
            truth = json.loads((capture / "evaluation" / f"{row['id']}.json").read_text())
            evaluation.append({"id": row["id"], "place": view["planned_place"],
                               "T_world_optical": truth["T_world_optical"],
                               "stamp_ns": row["stamp_ns"]})
        write_json(output / f"{role}.json", {"schema_version": 1,
            "scene_id": config["scene_id"], "sensor_input": "RGB only",
            "frames": sensor})
        write_json(output / "evaluation" / f"{role}.json", {"schema_version": 1,
            "labels": evaluation, "use": "evaluation only; not encoder input"})
        summary[role] = {"frames": report["frame_count"],
                         "world_sha256": config["world_sha256"],
                         "capture": str(capture)}
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-extensions", action="store_true")
    args = parser.parse_args()
    captures = {}
    roles = ("reference", "development", "development_reverse", "development_cross") \
        if args.include_extensions else ("reference", "development")
    for role in roles:
        root = ROOT / ".lab/queue" / f"loop-house-{role.replace('_', '-')}-rgbd"
        captures[role] = sorted(root.glob("attempt-*/capture"))[-1]
    print(json.dumps(prepare(captures, ROOT / ".lab/datasets/loop-house-v1"),
                     ensure_ascii=False, indent=2))
