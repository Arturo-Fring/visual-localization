"""Резерв при отказе основной карты. Согласие разнородных опор в единицах шага."""

import json

import numpy as np
from common import D


def choice(a, b, c, step):
    if a["n"]:
        return a
    if (
        b["n"]
        and c["n"]
        and np.linalg.norm(np.subtract(b["center"], c["center"])) < 0.35 * step
    ):
        return b
    return {"n": 0}


if __name__ == "__main__":
    out = D / "agree"
    out.mkdir(exist_ok=True)
    link = out / "sparse.npz"
    if not link.exists():
        link.symlink_to("../clean/sparse.npz")
    data = np.load(link)
    step = np.median(
        np.linalg.norm(np.diff(data["T"][data["valid"], :, 3], axis=0), axis=1)
    )
    for split in ["queries", "stress"]:
        banks = [
            json.loads((D / t / f"{split}.json").read_text())
            for t in ("clean", "z_refine_pix", "clearnet")
        ]
        (out / f"{split}.json").write_text(
            json.dumps([choice(*rows, step) for rows in zip(*banks, strict=True)])
        )
