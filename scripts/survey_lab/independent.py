"""New camera stream with no reset on room entry/exit. Score only after replay."""

import hashlib
import json

import cv2
import numpy as np
from audit import error, vector
from deploy import Runtime
from evaluate import truth
from evidence import OUT, write
from inputs import ROOT, Frames
from scipy.special import expit


def stream():
    q = Frames("chess", True)
    q.base = q.base.parent / "seq-05"
    q.files = sorted(q.base.glob("*.color.png"))
    assert len(q.files) == 1000
    other = Frames("1_room", True)
    foreign = iter(other.queries())
    for i, k in enumerate(q.queries()):
        if i and i % 20 == 0:
            for _ in range(10):
                yield other, next(foreign)
        yield q, k


def digest(img):
    return hashlib.sha256(img.tobytes()).digest()


def run():
    cv2.setRNGSeed(42)
    folder = ROOT / "chess/submaps"
    w = np.array(json.loads((OUT / "audit.json").read_text())["fit"]["w"])
    modes = {
        "always": Runtime(folder / "runtime", "always"),
        "online": Runtime(folder / "runtime", "online"),
        "focal": Runtime(folder / "runtime", "online"),
    }
    f = Frames("chess")
    seen = {digest(f.rgb(i)) for i in f.survey()}
    predictions = []
    for q, i in stream():
        img = q.rgb(i)
        assert digest(img) not in seen
        answers = {}
        for name, model in modes.items():
            K = q.K.copy()
            if name == "focal":
                K[0, 0] *= 1.10
                K[1, 1] *= 1.10
            row, result = model.step(img, K)
            answers[name] = result.get("stream")
            if name == "always":
                accepted = [
                    (float(expit(w[0] + np.array(vector(h)) @ w[1:])), h)
                    for h in row["h"]
                ]
                best = max(accepted, key=lambda pair: pair[0], default=(0, None))
                answers["trained"] = best[1] if best[0] >= 0.9 else None
        predictions.append((q, i, answers))
    (ROOT / "independent.json").write_text(
        json.dumps([(q.site, i, h) for q, i, h in predictions])
    )
    m = np.load(folder / "map.npz")
    survey = truth(f, f.survey())
    base = truth(f, m["ids"])
    queries = truth(q, q.queries())
    output = {}
    for name in [*modes, "trained"]:
        good = []
        counts = {
            "unknown": 0,
            "false": 0,
            "known": 0,
            "answered": 0,
            "correct": 0,
            "gross": 0,
            "addresses": 0 if name != "trained" else None,
        }
        for frame, i, answers in predictions:
            d = answers[name]
            if frame.site != "chess":
                counts["unknown"] += 1
                counts["false"] += int(d is not None)
                continue
            gt = queries[len(good)]
            known = np.min(np.linalg.norm(survey[:, :3, 3] - gt[:3, 3], axis=1)) <= 1
            counts["known"] += int(known)
            good.append(False)
            if not d or not known:
                continue
            counts["answered"] += 1
            dist, a = error(d, {"gt": gt}, base)
            good[-1] = bool(dist <= 0.5 and a <= 20)
            counts["correct"] += int(good[-1])
            counts["gross"] += int(dist > 2 or a > 60)
            if name != "trained":
                nearest = np.argmin(np.linalg.norm(base[:, :3, 3] - gt[:3, 3], axis=1))
                counts["addresses"] += int(d["address"] == nearest)
        counts["after_return"] = [
            next((j for j, ok in enumerate(good[k : k + 20]) if ok), None)
            for k in range(20, 200, 20)
        ]
        output[name] = counts
    print(output, flush=True)
    write("independent", output)


if __name__ == "__main__":
    run()
