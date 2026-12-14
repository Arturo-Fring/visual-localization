"""Потоковый вариант для неполного банка. Подтверждение захвата при смене места."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from online import Localizer

# isort: split
import torch
from acquisition import Acquisition, mask_graph
from descent import descend
from pairs import Retrieval
from relations import Geometry
from transport import Surface, Transport
from visual import ROOT


class Reduced(Retrieval):
    def __init__(self, index, keep):
        self.ids = torch.tensor(np.flatnonzero(np.repeat(keep, 6)), device="cuda")
        self.vec = index.vec[self.ids]
        self.desc = index.desc[self.ids]

    def match(self, vec, q, exclude=None, count=20):
        hits = super().match(vec, q, exclude, count)
        hits["view"] = self.ids[hits["view"].long()].int()
        return hits


class Guarded:
    def __init__(self, keep=None, policy="spatial"):
        self.engine = e = Localizer()
        if keep is not None:
            if keep.dtype != np.bool_ or keep.shape != (950,) or keep.sum() < 4:
                raise ValueError(
                    "Нужны флаги 950 станций и как минимум четыре доступные панорамы"
                )
            e.index = Reduced(e.index, keep)
            e.mapper.graph = mask_graph(e.mapper.graph, keep)
            e.geo = Geometry(e.mapper.graph)
            e.address_graph = mask_graph(e.address_graph, keep)
            e.transport = Transport(
                Surface(e.address_graph), e.mapper.graph, mode="fresh"
            )
        self.gate = Acquisition(e.address_graph, policy)

    def reset(self):
        self.engine.reset()
        self.gate.reset()

    def step(self, rgb, dt):
        result = self.engine.step(rgb, dt)
        trace = self.engine.trace
        rows = [row for row, _ in trace["branches"]]
        pose = (
            np.r_[result["station"], 0, 0, result["xyz"]]
            if result is not None
            else None
        )
        accepted = self.gate.step(pose, rows, trace["score"], dt)
        self.trace = {"inner": trace, "estimate": result, "accepted": accepted}
        if not accepted:
            return None
        # Диагностическое поле после закрытого опыта. Исходный адрес не меняется.
        return dict(
            result,
            place_refined=int(
                descend(
                    self.engine.address_graph,
                    result["station"],
                    np.asarray(result["xyz"]),
                )
            ),
        )


if __name__ == "__main__":
    from interruptions import forbid_reference

    sys.addaudithook(forbid_reference)
    cv2.setNumThreads(1)
    masks = {"world": None, "cut": "available.npy", "east": "available_east.npy"}
    mask = masks[sys.argv[1]]
    model = Guarded(None if mask is None else np.load(ROOT / mask))
    folder = Path(sys.argv[2])
    dt = np.load(folder / "dt.npy")
    for i, interval in enumerate(dt[: int(sys.argv[3])]):
        rgb = cv2.cvtColor(cv2.imread(str(folder / f"{i:05}.png")), cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        ans = model.step(rgb, interval)
        print(
            json.dumps(
                {
                    "frame": i,
                    "answer": ans,
                    "ms": (time.perf_counter() - start) * 1000,
                    "waiting": ans is None and model.trace["estimate"] is not None,
                },
                allow_nan=False,
            ),
            flush=True,
        )
