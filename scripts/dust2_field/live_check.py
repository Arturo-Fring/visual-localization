"""Сверка рабочего входа RGB с ранее посчитанными ответами без кэша признаков."""

import json

import cv2
import torch
from field_data import FINAL, N, P
from stream_field import Passive


def run():
    assert FINAL
    tracker = Passive()
    rows = []
    for i in range(N):
        if i % 150 == 0:
            tracker.reset()
        rgb = cv2.cvtColor(
            cv2.imread(str(P / "probes" / f"{i:05}.png")), cv2.COLOR_BGR2RGB
        )
        rows.append(tracker.observe(rgb))
    (P / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(P, len(rows), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run()
