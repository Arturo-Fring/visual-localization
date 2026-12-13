"""Длительность потери связи при переносе и первом входе. Номер кадра не является временем."""

import json

import numpy as np
from room_data import ROOT
from workspace import clips


def run(mode):
    p = ROOT / "eval/local" / mode
    data = np.load(p / "trace.npz")
    intervals = {s: np.load(ROOT / "test" / s / "dt.npy") for s in set(data["site"])}
    result = {}
    for variant in ("frame", "plain", "full"):
        report = {}
        for kind in ("cold", "switch"):
            times = []
            censored = 0
            failures = 0
            for clip, values in zip(
                clips("test"), data[variant].reshape(25, 120, 9), strict=True
            ):
                changes = np.flatnonzero([s != clip[0][0] for s, _ in clip])
                bound = int(changes[0]) if len(changes) else len(clip)
                a, b = (0, bound) if kind == "cold" else (bound, len(clip))
                if b == a or not values[a, 0]:
                    continue
                hit = np.flatnonzero(values[a:b, 3])
                stop = a + hit[0] if len(hit) else b
                failures += int(values[a:stop, 4].sum())
                if stop == b:
                    censored += 1
                else:
                    times.append(
                        float(sum(intervals[s][i] for s, i in clip[a + 1 : stop + 1]))
                    )
            report[kind] = {
                "seconds": times,
                "censored": censored,
                "gross_before_first": failures,
            }
        result[variant] = report
    (p / "recovery.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        mode,
        [
            (
                name,
                len(r["seconds"]),
                r["censored"],
                np.percentile(r["seconds"], [50, 90]).round(2),
            )
            for name, r in result["full"].items()
        ],
    )


if __name__ == "__main__":
    for m in ["stereo", "sensor"]:
        run(m)
