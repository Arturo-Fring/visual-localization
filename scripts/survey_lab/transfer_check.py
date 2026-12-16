"""Re-estimate ROOM weights on one development building only."""

import json

import numpy as np
from decision import allowed, matrix, records
from inputs import ROOT
from labels import Labels
from scipy.special import expit
from train import fit


def samples(split):
    truth = Labels("sensor", split)
    for clip, order in zip(records("sensor", split), truth.clips, strict=True):
        for frame, x, (s, i) in zip(clip, matrix(clip), order, strict=True):
            target = truth.target(s, i)
            selected = [j for j, h in enumerate(frame["h"]) if allowed(h, "full")]
            rows = [frame["h"][j] for j in selected]
            errors = [truth.error(s, i, h) for h in rows]
            yield s, target, rows, x[selected], errors


def main():
    out = {}
    original = np.load(".lab/room/weights.npz")["full"]
    test = list(samples("test"))
    for site, other in (("office", "apartment_0"), ("apartment_0", "office")):
        # Exclude all candidates from the held-out map and rebuild history features
        # on the source-only stream separately below.
        xx, yy = [], []
        truth = Labels("sensor", "dev")
        for clip, order in zip(records("sensor", "dev"), truth.clips, strict=True):
            if any(s != site for s, i in order):
                continue
            filtered = [
                dict(f, h=[h for h in f["h"] if h["site"] == site]) for f in clip
            ]
            for f, x, (s, i) in zip(filtered, matrix(filtered), order, strict=True):
                if not len(x):
                    continue
                xx.append(x)
                yy.extend(
                    truth.target(s, i) >= 0 and truth.error(s, i, h)[0] <= 0.5
                    for h in f["h"]
                )
        w = fit(np.vstack(xx), np.array(yy, dtype=float))
        result = {"training": len(yy)}
        for name, model in [("source", w), ("both", original), ("rule", None)]:
            for tag in [other, "apartment_1"]:
                counts = {
                    "n": 0,
                    "known": 0,
                    "accepted": 0,
                    "correct": 0,
                    "place": 0,
                    "false": 0,
                    "gross": 0,
                }
                for s, t, rows, x, errors in test:
                    if s != tag:
                        continue
                    counts["n"] += 1
                    counts["known"] += int(t >= 0)
                    if not rows:
                        continue
                    scores = (
                        expit(model[0] + x @ model[1:])
                        if model is not None
                        else np.array(
                            [
                                h["n"]
                                * np.sqrt(h["fraction"])
                                * min(1, h["area"] / 0.08)
                                / (1 + h["err"] / 3)
                                for h in rows
                            ]
                        )
                    )
                    j = int(scores.argmax())
                    if scores[j] < (0.9 if model is not None else 9):
                        continue
                    distance, place = errors[j]
                    counts["accepted"] += 1
                    counts["false"] += int(t < 0)
                    counts["correct"] += int(t >= 0 and distance <= 0.5)
                    counts["place"] += int(t >= 0 and t == place)
                    counts["gross"] += int(t >= 0 and distance > 2)
                result[name + "-" + tag] = counts
        out[site] = result
        print(site, result, flush=True)
    (ROOT / "transfer.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
