"""Повторная трассировка выбранных кадров. Сверяем все численные гипотезы с журналом."""

import cv2
import numpy as np
from propose import image_file
from solve import Mapper
from track import Tracker
from visual import ROOT, read


def make(name, first, n):
    m = Mapper()
    tracker = Tracker(m)
    feat = read(name, ["p", "counts"])
    ends = np.r_[0, np.cumsum(feat["counts"])]
    matches = dict(np.load(ROOT / f"matches/{name}.npz"))
    seq = dict(np.load(ROOT / f"seq_{name}.npz"))
    offsets = np.r_[0, np.cumsum(seq["lengths"])]
    choices = np.load(ROOT / f"consensus_{name}.npz")["idx"]
    folder = ROOT / "trace" / name
    folder.mkdir(exist_ok=True, parents=True)
    for i in range(first, first + n):
        if name == "test" and i % 80 == 0:
            tracker = Tracker(m)
        image = cv2.imread(str(image_file(name, i)), 0)
        h, branches = tracker.step(
            image,
            feat["p"][ends[i] : ends[i + 1]],
            {k: v[i] for k, v in matches.items()},
            seq["dt"][i],
        )
        np.testing.assert_allclose(h, seq["h"][offsets[i] : offsets[i + 1]], atol=1e-6)
        k = choices[i]
        if k < 0:
            continue
        _row, (q, xyz, R, ix) = branches[k]
        vid = np.searchsorted(m.off, ix, side="right") - 1
        view = np.bincount(vid).argmax()
        mask = vid == view
        np.savez(folder / f"{i:05}.npz", q=q, xyz=xyz, mask=mask, view=view, ix=ix, R=R)
    print(name, first, n, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    make("test", 2960, 80)
    make("repeat", 0, 480)
