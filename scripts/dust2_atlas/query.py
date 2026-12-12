"""Одинаковый Motion safe на всех банках 3D-опор без калибровки по запросам."""

import json
import sys
import time

import cv2
import torch
from common import D, key
from locate import CameraMap

if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        model = CameraMap(tag, "safe")
        for folder in ["queries", "stress"]:
            out = D / tag / (folder + ".json")
            t = time.perf_counter()
            rows = []
            for i, f in enumerate(sorted((D / folder).glob("*.png"))):
                assert int(f.stem) == i
                p = model.predict(*key(i, folder))
                p.pop("support", None)
                rows.append(p)
            print(
                tag,
                folder,
                len(rows),
                sum(r["n"] > 0 for r in rows),
                time.perf_counter() - t,
                flush=True,
            )
            out.write_text(json.dumps(rows))
        del model
