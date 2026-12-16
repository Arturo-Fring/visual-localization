"""Station-local appearance updates. RGB evidence first, paired controls only for evaluation."""

import json
from collections import Counter

import cv2
import numpy as np
from bank import load
from evidence import write
from infer import infer
from inputs import ROOT, Frames
from vision import move

FOLDER = ROOT / "office/submaps"


def evidence(mode, refs, frames, ids):
    camera = Frames("office", True, mode)
    report = infer(FOLDER / (mode + ".json"))
    votes = Counter()
    observations = []
    for t, r in enumerate(report["rows"]):
        h = r["decisions"].get("stream")
        if not h:
            continue
        j = h["j"]
        _, _, uv, _, xyz = refs[j]
        p = move(xyz, np.linalg.inv(h["T"])) @ camera.K.T
        xy = np.rint(p[:, :2] / p[:, 2:].clip(0.01)).astype(int)
        x, y = xy.T
        keep = np.where((p[:, 2] > 0.25) & (x >= 4) & (y >= 4) & (x < 476) & (y < 356))[
            0
        ]
        if not len(keep):
            continue
        a, b = np.rint(uv[keep]).astype(int).T
        x, y = xy[keep].T
        src = cv2.GaussianBlur(frames.rgb(ids[j]), (7, 7), 2)[b, a].astype(float)
        img = cv2.GaussianBlur(camera.rgb(t), (7, 7), 2)
        err = np.mean(abs(src - img[y, x]), axis=1)
        flags = err > 50
        for k, pos, flag in zip(keep, xy[keep], flags):
            key = (t // 30, j, int(k))
            votes[key] = max(0, votes[key] + (1 if flag else -1))
            observations.append((t, *pos, bool(flag), votes[key] >= 3, *key))
    return observations


def evaluate(mode, observations):
    # Masks computed from the paired simulator images cannot influence inference.
    base = Frames("office", True, "new")
    alt = Frames("office", True, mode)
    result = Counter()
    last = -1
    suspects = set()
    for t, x, y, flag, stable, clip, j, k in observations:
        if t != last:
            last = t
            actual = (alt.rgb(t) != base.rgb(t)).any(2)
        hit = actual[y, x]
        result["samples"] += 1
        result["changed"] += int(hit)
        result["flag"] += int(flag)
        result["tp"] += int(flag and hit)
        result["repeated"] += int(stable)
        result["tp_repeated"] += int(stable and hit)
        if stable:
            suspects.add((clip, j, k))
    result["suspect_points"] = len(suspects)
    (ROOT / f"{mode}-review.json").write_text(json.dumps(sorted(suspects)))
    return result


def compare():
    f, m, refs, _ = load("office", "submaps", "base")
    cover = json.loads((ROOT / "drives/office/coverage.json").read_text())
    output = {}

    def successes(mode):
        rows = json.loads((FOLDER / (mode + ".scored.json")).read_text())["rows"]
        return np.array(
            [
                r["known"] == 1
                and (h := r["decisions"].get("stream")) is not None
                and h["local"][0] <= 0.5
                and h["local"][1] <= 20
                for r in rows
            ]
        )

    for mode in ("new", "door", "chair"):
        observations = evidence(mode, refs, f, m["ids"])
        stats = evaluate(mode, observations)
        if mode != "new":
            exposed = np.array(cover[mode]) > 0.05
            a, b = successes("new"), successes(mode)
            stats.update(
                exposed=int(exposed.sum()),
                before=int(sum(a & exposed)),
                after=int(sum(b & exposed)),
            )
        output[mode] = dict(stats)
        print(mode, output[mode], flush=True)
    write("changes", output)


if __name__ == "__main__":
    compare()
