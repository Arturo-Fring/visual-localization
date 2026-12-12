"""Сводка с блоками по маршрутам. Кадры одного прохода зависимы."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(".lab/dust2/topology")
SITES = ["mid", "court", "vault"]


def read(s, name):
    return json.loads((ROOT / s / "eval" / f"{name}.json").read_text())


def difference(tables, a, b):
    delta = np.concatenate([np.subtract(r[a]["pass"], r[b]["pass"]) for r in tables])
    rng = np.random.default_rng(8152)
    resampled = rng.choice(delta, (10000, len(delta))).mean(1) / 150
    return {
        "diff": int(delta.sum()),
        "pass_delta": delta.tolist(),
        "ci": np.percentile(resampled, [2.5, 97.5]).tolist(),
    }


def compare(key):
    tables = [read(s, key)["result"] for s in SITES]
    paired = {
        a + "_" + b: difference(tables[1:], a, b)
        for a, b in [
            ("graph", "pnp"),
            ("graph", "speed"),
            ("graph", "hold"),
            ("bank_cover", "bank_uniform"),
            ("edges_0.3_0.03", "salad"),
            ("edges_0.3_0.03", "xy_0.3_0.03"),
            ("add_directed_1", "salad"),
            ("add_directed_1", "add_random_1"),
            ("add_sight_1", "add_random_1"),
        ]
    }
    for tag in [
        "salad",
        "xy_0.3_0.03",
        "geo_0.3_0.03",
        "edges_0.3_0.03",
        "add_directed_1",
        "add_random_1",
        "add_weak_1",
        "add_sight_1",
        "pnp",
        "hold",
        "speed",
        "graph",
        "bank_landmark",
        "bank_uniform",
        "bank_cover",
        "bank_random",
        "bank_cover_graph",
    ]:
        print(
            tag, *[str(r[tag]["correct"]) + "/" + str(r[tag]["gross"]) for r in tables]
        )
    return paired


if __name__ == "__main__":
    for s in SITES:
        a = read(s, "space")
        print(
            s,
            "cells",
            [
                (
                    k,
                    round(a["cells"][k]["precision"], 3),
                    round(a["cells"][k]["recall"], 3),
                )
                for k in ["slice", "contact", "tube0.3"]
            ],
        )
        print(
            "routes",
            [
                (k, v["valid"] if isinstance(v, dict) else v)
                for k, v in a["routes"].items()
            ],
        )
        print(
            "split",
            [
                (k, v["count"], v["split"], round(v["los"], 3))
                for k, v in a["split"].items()
            ],
        )
        print(
            "roles",
            [(k, round(v["accuracy"], 3)) for k, v in a["roles"].items()],
            Counter(x[0] for x in a["roles"]["2.556"]["pred"]),
        )
    paired = {}
    for key in ["visual", "offset_visual"]:
        if all((ROOT / s / "eval" / f"{key}.json").exists() for s in SITES):
            print(key)
            paired[key] = compare(key)
    if all((ROOT / s / "eval/confirm.json").exists() for s in SITES):
        for folder in ("passes", "offset", "reserve"):
            rows = [read(s, "confirm")[folder] for s in SITES]
            paired[folder + "_extra"] = {
                k: difference(rows[1:], "directed", k)
                for k in ["speed", "random", "directed_unguarded"]
            }
            if folder == "reserve":
                print(
                    "reserve  ·  правильное место / ошибка > 2 м  ·  Mid, Court, Vault"
                )
                for k in rows[0]:
                    print(
                        k,
                        *[
                            str(r[k]["correct"]) + "/" + str(r[k]["gross"])
                            for r in rows
                        ],
                    )
    (ROOT / "comparison.json").write_text(json.dumps(paired, indent=2) + "\n")
