"""Compare rejected loop policies without retraining, rebuilding banks or moving anchors."""

import json
import networkx as nx
import numpy as np
from inputs import ROOT
from infer import Policy
from audit import error, examples
from evidence import write


def replay(name, mode, kind):
    folder = ROOT / name
    p = Policy(folder)
    bad = set()
    rows = json.loads((ROOT / (name.replace("/", "-") + "-conflicts.json")).read_text())
    for r in rows:
        reject = r["n"] < 200 or r["ratio"] > 0.05
        if r["loop"] and reject:
            bad.update([r["i"], r["j"]])
        if (kind == "none" and r["loop"]) or (
            kind != "plain" and reject and (r["loop"] or kind == "all")
        ):
            p.links.remove_edge(r["i"], r["j"])
    data = json.loads((folder / (mode + ".json")).read_text())
    results = []
    for r in data["rows"]:
        decision = p.predict(r, data["refs"]).get("stream")
        if decision and kind == "caution":
            h = next(h for h in r["h"] if h["ref"] == decision["ref"])
            if h["j"] in bad and h["time"] <= h["graph"]:
                decision = None
                p.last = None
        results.append(decision)
    scored, base = examples(folder, mode)
    out = dict(
        components=nx.number_connected_components(p.links),
        accepted=0,
        poses=0,
        addresses=0,
        gross=[],
        unknown=[],
    )
    for i, (r, h) in enumerate(zip(scored, results, strict=True)):
        if not h:
            continue
        out["accepted"] += 1
        d, a = error(h, r, base)
        if r["known"] == 1:
            out["addresses"] += int(h["address"] == r["truth"])
            out["poses"] += int(d <= 0.5 and a <= 20)
            if d > 2 or a > 60:
                out["gross"].append(i)
        if r["known"] == -1:
            out["unknown"].append(i)
    return out


if __name__ == "__main__":
    out = {}
    for name in (
        "apartment_0/full",
        "chess/submaps",
        "1_room/submaps",
        "3_walking_xyz/submaps",
        "office/submaps",
    ):
        for mode in (
            ["base", "new", "door", "chair"] if name == "office/submaps" else ["base"]
        ):
            result = {
                k: replay(name, mode, k)
                for k in ("plain", "none", "all", "loops", "caution")
            }
            print(
                name,
                mode,
                [
                    (
                        v["components"],
                        v["poses"],
                        v["addresses"],
                        len(v["gross"]),
                        len(v["unknown"]),
                    )
                    for v in result.values()
                ],
                flush=True,
            )
            out[name + "/" + mode] = result
    write("replay", out)
