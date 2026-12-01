#!/usr/bin/env python3
"""Отдельно оценить уже сохранённые RGB-ориентации по истинным позам."""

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
from scipy.spatial.transform import Rotation

from uirs.research.lab import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotations", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = json.loads(args.rotations.read_text())
    names = [node["id"] for node in result["nodes"]]
    truth = [np.asarray(json.loads((args.capture / "evaluation" / (name + ".json"))
                                   .read_text())["T_world_optical"])[:3, :3]
             for name in names]
    estimated = [np.asarray(node["R_common_camera"]) for node in result["nodes"]]
    # Неизвестный глобальный поворот убираем только при оценке по первой камере.
    gauge = truth[0] @ estimated[0].T
    errors = [float(np.degrees(Rotation.from_matrix(
        actual.T @ gauge @ predicted).magnitude()))
        for actual, predicted in zip(truth, estimated)]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "evaluation.json", {
        "nodes": len(names), "anchor": names[0],
        "median_orientation_error_deg": float(np.median(errors)),
        "max_orientation_error_deg": float(np.max(errors)),
        "errors": [{"id": name, "orientation_error_deg": error}
                   for name, error in zip(names, errors)],
        "protocol": "GT используется только после записи RGB-оценок; глобальный поворот фиксирован по первой камере.",
    })
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.plot(errors, marker="o", markersize=3)
    axis.set(xlabel="Индекс наблюдения", ylabel="Ошибка ориентации, градусы",
             title="Согласование вращений RGB-графа")
    fig.tight_layout()
    fig.savefig(args.output / "rotation-errors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
