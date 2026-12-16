"""Can synthetic observations repair actual abstentions? No replacement of accepted photos."""

import json

from evidence import write
from inputs import ROOT


def fill(name, mode):
    folder = ROOT / name
    # Use frame-wise decisions so history on skipped second stages cannot leak in.
    real, extra = [
        json.loads((folder / (s + ".scored.json")).read_text())["rows"]
        for s in ("sparse", mode)
    ]
    rejected = accepted = correct = tight = gross = 0
    repaired = []
    for i, (r, h) in enumerate(zip(real, extra, strict=True)):
        if "graph" in r["decisions"]:
            continue
        rejected += 1
        decision = h["decisions"].get("graph")
        if not decision:
            continue
        witness = next(w for w in h["h"] if w["ref"] == decision["ref"])
        if mode == "hybrid" and not witness["v"]:
            continue
        accepted += 1
        d, a = decision["local"]
        if d <= 0.5 and a <= 20:
            correct += 1
            repaired.append(i)
        tight += int(d <= 0.05 and a <= 5)
        gross += int(d > 2 or a > 60)
    return {
        "attempted": rejected,
        "accepted": accepted,
        "correct": correct,
        "tight": tight,
        "gross": gross,
        "frames": repaired,
    }


if __name__ == "__main__":
    result = {
        name: {mode: fill(name, mode) for mode in ("virtual", "hybrid", "budget")}
        for name in ("apartment_0/full", "chess/submaps")
    }
    write("fallback", result)
    for k, v in result.items():
        print(
            k,
            [
                (m, x["attempted"], x["accepted"], x["correct"], x["gross"])
                for m, x in v.items()
            ],
        )
