"""Различаем конфликт далёких поз и поправку в окрестности уже выбранной."""

import json
import sys

import numpy as np
from labels import Labels
from room_data import ROOT


def run(mode, site):
    test = Labels(mode, "test")
    data = json.loads((ROOT / "probes" / mode / (site + ".json")).read_text())
    out = {}
    for kind in ("mesh", "texture", "gauss"):
        times = []
        correct = []
        errors = []
        for b, j, candidates in data:
            s, i = test.clips[b][j]
            if s != site or test.target(s, i) < 0:
                continue

            def error(xy, s=s, i=i):
                return float(test.error(s, i, {"site": s, "xy": xy})[0])

            first = candidates[0]
            before = error(first["xy"])
            _, xyz, ms = first[kind]
            times.append(ms)
            if len(candidates) == 2:
                right = np.array([error(h["xy"]) <= 0.5 for h in candidates])
                if right.sum() == 1:
                    n = int(np.argmax([h["n"] for h in candidates]))
                    p = int(np.argmax([h[kind][0] for h in candidates]))
                    correct.append([right[0], right[n], right[p]])
            if j % 10 == 0 and first["score"] >= 0.9:
                errors.append(
                    [
                        before,
                        error(xyz[:2]) if xyz is not None else before,
                        xyz is not None,
                    ]
                )
        e = np.array(errors)
        out[kind] = {
            "n": len(e),
            "updated": int(e[:, 2].sum()),
            "median": np.median(e[:, :2], 0).tolist(),
            "p90": np.percentile(e[:, :2], 90, axis=0).tolist(),
            "fail": (e[:, :2] > 0.5).sum(0).tolist(),
            "pairs": len(correct),
            "wins": np.asarray(correct).reshape(-1, 3).sum(0).astype(int).tolist(),
            "ms": float(np.mean(times)),
        }
        print(
            mode,
            site,
            kind,
            len(correct),
            out[kind]["wins"],
            np.round(out[kind]["median"], 3),
            out[kind]["fail"],
            flush=True,
        )
    (ROOT / "eval/local" / mode / (site + "_render.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(*name.split("/"))
