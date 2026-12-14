"""Длительное отсутствие на карте. Никаких сигналов переключения для Localizer."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from visual import ROOT


def forbid_reference(event, args):
    if (
        event == "open"
        and isinstance(args[0], (bytes, str))
        and "eval" in Path(str(args[0])).parts
    ):
        raise RuntimeError("Чтение эталона при выводе")


def run():
    sys.addaudithook(forbid_reference)
    from online import Localizer

    cv2.setNumThreads(1)
    loc = Localizer(transport="--transport" in sys.argv)
    # Непрерывная обработка без сброса. Для расчёта метрик запоминаем источник после вызова.
    for name, start, end in [
        ("repeat", 0, 160),
        ("office", 0, 480),
        ("repeat", 160, 320),
        ("apartment_0", 0, 480),
        ("repeat", 320, 480),
    ]:
        path = ROOT / name if name == "repeat" else ROOT.parent / "studio/drives" / name
        dt = np.load(path / "dt.npy")
        folder = path if name == "repeat" else path / "rgb"
        for i in range(start, end):
            rgb = cv2.cvtColor(
                cv2.imread(str(folder / f"{i:05}.png")), cv2.COLOR_BGR2RGB
            )
            t = time.perf_counter()
            answer = loc.step(rgb, dt[i])
            print(
                json.dumps(
                    {
                        "scene": name,
                        "i": i,
                        "dt": float(dt[i]),
                        "answer": answer,
                        "ms": 1000 * (time.perf_counter() - t),
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
