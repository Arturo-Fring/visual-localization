"""Другой поток случайных чисел и отдельный выход, без изменения записей Transfer."""

import sys

from room_data import ROOT
from workspace import sites

if __name__ == "__main__":
    action = sys.argv[1]
    if action in ("capture", "plan"):
        import streams

        for site in sites("test"):
            getattr(streams, action)(site, ["test"], output=ROOT, offset=14122026)
    else:
        import vision

        vision.ROOT = ROOT
        names = ["test/" + s for s in sites("test")]
        vision.cv2.setNumThreads(1)
        if action == "keys":
            for name in names:
                (ROOT / name / "keys").mkdir(exist_ok=True)
                with vision.ThreadPoolExecutor(4) as pool:
                    list(pool.map(vision.key, vision.paths(name)))
        elif action == "images":
            vision.networks(names)
        else:
            raise ValueError(action)
