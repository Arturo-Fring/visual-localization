"""Ошибка метрической карты по камерам обследования. Только для оценки."""

import json
import sys

import numpy as np
from workspace import ROOT


def check(site, file):
    p = ROOT / "atlas" / site
    gt = np.load(p / "eval/survey.npy")
    path = p / "metric"
    measured = np.load(path / "backproject.npz")
    err = np.rad2deg(np.abs(measured["pitch"] - gt[:, 4]))
    report = {"pitch": np.percentile(err, [50, 90, 99, 100]).tolist()}
    for key, poses in dict(np.load(path / (file + ".npz"))).items():
        ok = np.isfinite(poses[:, 0])
        x = poses[ok, :2]
        y = gt[ok, :2]
        u, _, v = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
        u[:, -1] *= np.sign(np.linalg.det(u @ v))
        r = u @ v
        offset = y.mean(0) - x.mean(0) @ r
        error = np.linalg.norm(x @ r + offset - y, axis=1)
        angle = np.abs(
            np.angle(
                np.exp(1j * (poses[ok, 2] + np.arctan2(r[0, 1], r[0, 0]) - gt[ok, 3]))
            )
        )
        report[key] = {
            "n": len(x),
            "ate": np.percentile(error, [50, 90, 100]).tolist(),
            "yaw": np.percentile(np.degrees(angle), [50, 90, 100]).tolist(),
        }
        print(
            site,
            key,
            len(x),
            np.percentile(error, [50, 90, 100]).round(3),
            np.percentile(np.degrees(angle), [50, 90, 100]).round(2),
        )
    (p / "eval" / (file + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for s in sys.argv[2:]:
        check(s, sys.argv[1])
