"""Поиск пути от произвольного RGB с калибровкой стенда. Без журнала и GT."""

import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from decisions import choose
from deploy import Runtime
from route import CELL, Planner
from sensors import B, folder


def locate(site, path, goal, profile):
    key = {"office": "joint-office", "apartment_0": "joint"}[site]
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (360, 480):
        raise ValueError("Ожидается RGB 480 × 360 с калибровкой карты")
    plan = Planner(profile, key=key)
    # Из старого пакета нужны только дескрипторы и локальные XYZ тех же S.
    with np.load(B / site / "map.npz") as m:
        K = m["K"]
        np.testing.assert_array_equal(
            m["ids"], np.load(folder(site) / "map.npz")["ids"]
        )
    model = Runtime(folder(site) / "runtime", "always")
    tick = time.perf_counter()
    row, _ = model.step(image, K)
    h = choose(row["h"])
    result = {
        "goal": goal,
        "profile": profile,
        "station": None,
        "place": None,
        "top": [],
    }
    if h:
        result.update(station=h["j"], T=h["T"], inliers=h["n"])
        cell = plan.cell(plan.xy(h))
        if cell is not None and plan.g["mask"][cell]:
            result["place"] = int(plan.g["labels"][cell])
    status, path = plan.plan(h, goal)
    if path:
        for i, j in path:
            assert plan.g["mask"][i, j]
            label = int(plan.g["labels"][i, j])
            if not result["top"] or label != result["top"][-1]:
                result["top"].append(label)
    print(
        status,
        result["station"],
        result["place"],
        result["top"],
        max(0, len(path) - 1) * CELL,
    )
    result.update(
        status=status,
        ij=path,
        seconds=time.perf_counter() - tick,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (B / site / "request.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    locate(
        sys.argv[1],
        Path(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4] if len(sys.argv) > 4 else "base",
    )
