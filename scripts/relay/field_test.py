"""Повтор головы потока, включая настоящие неоднозначности. Запись только того, что видел клиент."""

import json
import sys
import time

import cv2
import numpy as np
from interruptions import forbid_reference
from visual import ROOT


def run():
    sys.addaudithook(forbid_reference)
    from online import Localizer

    cv2.setNumThreads(1)
    engine = Localizer()
    for scene, first, end in [
        ("test", 2960, 3040),
        ("repeat", 4960, 5040),
        ("blind", 0, 384),
    ]:
        engine.reset()
        dt = np.load(ROOT / scene / "dt.npy")
        for i in range(first, end):
            rgb = cv2.cvtColor(
                cv2.imread(str(ROOT / scene / f"{i:05}.png")), cv2.COLOR_BGR2RGB
            )
            t = time.perf_counter()
            answer = engine.step(rgb, dt[i])
            print(
                json.dumps(
                    {
                        "scene": scene,
                        "i": i,
                        "answer": answer,
                        "ms": 1000 * (time.perf_counter() - t),
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
