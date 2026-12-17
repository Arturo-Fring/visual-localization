"""Пересчёт ранних таблиц по первичным строкам и паспорт входов Office."""

import csv
import hashlib
import platform
from pathlib import Path

import cv2
import numpy as np
import scipy
from acquire import D, O
from paired import banks, sensors
from score import OUT, write


def rows(file):
    with (OUT.parent / (file + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def count(sample, key, label):
    return [
        len(sample),
        sum(r[key] == r[label] for r in sample),
        sum(r[key] == "-1" for r in sample),
    ]


def sha(file):
    with file.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


if __name__ == "__main__":
    result = {}
    a = rows("dust2-anchor/predictions")
    m = rows("dust2-motion/queries")
    for name in ("test", "test_stress"):
        result[name] = count([r for r in a if r["split"] == name], "final", "gt")
    for name in ("place", "anchor"):
        result[name] = [count(group, name, name + "_gt") for group in (m[:95], m[95:])]
    assert result["test"][:2] == [640, 625] and result["place"][1][1] == 986
    for site in ("mid", "court", "vault"):
        a = rows("dust2-atlas/" + site + "-queries")
        result[site] = {
            k: count(
                [r for r in a if r["split"] == "queries" and r["method"] == k],
                "place",
                "target",
            )
            for k in ("loops", "clean", "dual", "joint")
        }
    assert result["court"]["clean"][1] + result["vault"]["clean"][1] == 142
    _f, _ex, q = sensors()
    assert q.queries() == list(range(450))
    inputs = [
        D / "K.npy",
        D / "eval/survey.npy",
        O / "eval/survey.npy",
        q.base / "eval/poses.npy",
        Path(".lab/sources/XFeat/weights/xfeat.pt"),
        Path.home() / ".cache/torch/hub/checkpoints/dino_salad.ckpt",
    ]
    write(
        "archives",
        {
            "scores": result,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "scipy": scipy.__version__,
            "hashes": {file.name + str(i): sha(file) for i, file in enumerate(inputs)},
            "K": q.K,
            "banks": banks(),
            "query": q.queries(),
        },
    )
