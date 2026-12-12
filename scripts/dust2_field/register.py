"""Повторная регистрация досъёмки только по RGB и командам относительного поворота."""

import json

import cv2
import numpy as np
import torch
from common import name
from features import local
from field_data import P
from locate import CameraMap
from observe import encode


def run():
    model = CameraMap("clean", "safe")
    received = np.load(P / "received.npz")
    n = 1 + max(int(received[k].max()) for k in received.files)
    files = [P / "survey" / name(i) for i in range(n)]
    assert len(list((P / "survey").glob("*.png"))) == n
    (P / "survey_keys").mkdir(exist_ok=True)
    records = []
    for i, f in enumerate(files):
        p, d = local(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
        np.savez(P / "survey_keys" / f"{i:05}.npz", p=p, d=d)
        r = model.predict(p, d)
        r.pop("support", None)
        records.append(r)
    (P / "registration.json").write_text(json.dumps(records))
    np.save(P / "survey_salad.npy", encode(files))
    print(P, n, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run()
