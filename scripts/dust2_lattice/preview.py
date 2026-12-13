"""Манифест входных RGB и времени для профилирования. Никаких координат."""

import json

import numpy as np
from sequence_graph import Z, rgbfile, schedule


def run():
    t = 0
    for clip in schedule("repeat")[:3]:
        for j, (tag, i) in enumerate(clip):
            t += float(np.load(Z / tag / "dt.npy")[i])
            print(
                json.dumps(
                    {"rgb": str(rgbfile(tag, i)), "timestamp": t, "reset": j == 0}
                )
            )


if __name__ == "__main__":
    run()
