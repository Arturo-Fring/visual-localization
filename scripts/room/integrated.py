"""Назначение собственного места и сравнение с общим контрольным разбиением."""

import json
import sys

import numpy as np
from decision import answer, matrix, rank, records
from floorplan import load
from labels import Labels
from places import nearest
from room_data import ROOT, SITES, bundle


def run(mode):
    test = Labels(mode, "test")
    policy = dict(np.load(ROOT / "weights.npz"))
    tables = {}
    for s in SITES:
        a = load(mode, s)
        g = np.load(bundle(mode, s) / "places.npz")
        tables[s] = nearest(a, g["labels"])
    result = {}
    candidates = []
    for block, order in zip(records(mode, "test"), test.clips, strict=True):
        for frame, x, (s, i) in zip(block, matrix(block), order, strict=True):
            hypotheses = frame["h"]
            label = test.target(s, i)
            target = -1
            if label >= 0:
                r, t, _ = test.map[s]
                target = int(tables[s]((test.poses[s][i, :2] - t) @ r.T))
            for variant in ("plain", "full"):
                h = answer(hypotheses, rank(hypotheses, x, policy, variant))
                offered = int(tables[h["site"]](h["xy"])) if h else -1
                valid = offered >= 0
                same = valid and label >= 0 and h["site"] == s
                exact = same and target == offered
                ref = same and test.error(s, i, h)[1] == label
                result.setdefault(variant, []).append(
                    [
                        label >= 0,
                        target >= 0,
                        h is not None,
                        valid,
                        exact,
                        ref,
                        valid and label < 0,
                    ]
                )
                if variant == "full":
                    candidates.append([s, i, h["site"] if h else None, offered, target])
    dest = ROOT / "eval/local" / mode
    data = {
        v: dict(
            zip(
                (
                    "known",
                    "supported",
                    "poses",
                    "offered",
                    "same",
                    "reference",
                    "outside",
                ),
                np.sum(a, 0).tolist(),
                strict=True,
            )
        )
        for v, a in result.items()
    }
    (dest / "physical.json").write_text(json.dumps(data, indent=2) + "\n")
    print(mode, data)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
