"""Подготовить контролируемую серию Anchor. Сведения о выборе остаются у оценщика."""

import json
import shutil

import numpy as np
from common import D

A = D.parent / "anchor"
poses = json.loads((A / "survey.json").read_text())
folder = D / "control_rgb"
folder.mkdir(exist_ok=True)
truth = []
for i, p in enumerate(poses):
    if p["center"][0] <= 5.7 and p["center"][1] <= 2:
        shutil.copyfile(A / "survey" / f"{i:04}.png", folder / f"{len(truth):05}.png")
        truth.append([*p["center"], *np.deg2rad([p["yaw"], p["pitch"]])])
np.save(D / "eval/control.npy", truth)
