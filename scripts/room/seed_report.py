"""Проверка начальной оценки азимута и положения после сборки."""

import sys

import numpy as np
from assess import ROOT, source, trajectory

for v in sys.argv[1:]:
    s = "office"
    a = np.load(ROOT / v / "atlas" / s / "metric/seed.npz")
    gt = np.load(source(s) / "eval/survey.npy")
    x = a["poses"]
    yaw = np.angle(np.exp(1j * (x[:, 2] - gt[:, 3])))
    err = np.angle(np.exp(1j * yaw) / np.exp(1j * yaw).sum())
    print(
        v,
        np.round(trajectory(x[:, :2], gt[:, :2])["ate"], 2),
        np.percentile(abs(np.degrees(err)), [50, 90, 99]).round(1),
    )
