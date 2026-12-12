"""Локализация из RGB без файлов оценки, кэшей запросов и поз старта."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from locator import PlaceLocator
from memory import Reachable


class Gate:
    """Причинная проверка скачка. После одного отказа старт глобальный."""

    def __init__(self):
        self.last = None

    def step(self, obs):
        center = obs.get("center")
        if (
            self.last is not None
            and center is not None
            and np.linalg.norm(np.subtract(center[:2], self.last[:2])) > 0.65
        ):
            self.last = None
            return {"node": -1, "n": 0, "decision": "jump"}
        self.last = center
        return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument(
        "--camera",
        type=Path,
        help="JSON с матрицей K, если оптика отличается от эталона",
    )
    parser.add_argument("--sequence", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    torch.set_num_threads(1)
    model = PlaceLocator()
    gate = Reachable(model.main.m)
    k = np.array(
        (json.loads(args.camera.read_text()) if args.camera else model.main.m)["K"]
    ).reshape(3, 3)
    answers = []
    for path in args.images:
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        if not args.camera and rgb.shape[:2] != (360, 480):
            parser.error("Для другой оптики нужна --camera")
        start = time.perf_counter()
        out = model.locate(rgb, k)
        if args.sequence:
            out = gate.step(out)
        out["elapsed_ms"] = (time.perf_counter() - start) * 1000
        out.pop("matches", None)
        answers.append(out)
        if not args.save:
            print(json.dumps(out), flush=True)
    if args.save:
        args.save.write_text(json.dumps(answers))
