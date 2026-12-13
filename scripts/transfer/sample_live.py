"""Проверка двух полных фрагментов без доступа к контрольным позам."""

import json

import numpy as np
from workspace import ROOT, clips

for j in (0, 9):
    t = 0
    for a, (site, i) in enumerate(clips("test")[j]):
        path = ROOT / "test" / site
        t += float(np.load(path / "dt.npy")[i])
        print(
            json.dumps(
                {
                    "rgb": str(path / "rgb" / f"{i:05}.png"),
                    "timestamp": t,
                    "reset": not a,
                }
            )
        )
