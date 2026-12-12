"""Резервный поиск по дополнительным ориентирам только при отказе основной карты."""

import json

import cv2
import numpy as np
import torch
from field_data import DIVISORS, FINAL, METHODS, REPEAT, D, N, P
from locate import CameraMap


def install(model, data):
    """Отдельный банк, исходные камеры остаются для проверки допустимости PnP."""
    n = len(data["xyz"])
    if n < 10:
        raise ValueError("Недостаточно дополнительных ориентиров")
    model.xyz = data["xyz"].astype("f")
    model.bank = torch.as_tensor(
        data["d"], device="cuda", dtype=torch.float16
    ).T.contiguous()
    model.track = np.arange(n)
    model.view = np.arange(n)
    model.uv = data["uv"]
    model.ids = data["ids"]


def run():
    base = json.loads((P / "base.json").read_text())
    assert len(base) == N
    missed = [i for i, row in enumerate(base) if not row["n"]]
    queries = []
    for i in missed:
        with np.load(P / "keys" / f"{i:05}.npz") as f:
            queries.append((f["p"], f["d"]))
    model = CameraMap("clean", "safe")
    print(P, len(missed), flush=True)
    for divisor in DIVISORS:
        for mode in METHODS:
            file = (REPEAT / D.name if FINAL else P) / f"new_{mode}_{divisor}.npz"
            out = P / f"rescue_{mode}_{divisor}.json"
            data = np.load(file)
            n = len(data["xyz"])
            rows = list(base)
            if n >= 10:
                install(model, data)
                for i, (p, d) in zip(missed, queries, strict=True):
                    r = model.predict(p, d)
                    r.pop("support", None)
                    rows[i] = r
            out.write_text(json.dumps(rows))
            print(P, mode, divisor, n, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run()
