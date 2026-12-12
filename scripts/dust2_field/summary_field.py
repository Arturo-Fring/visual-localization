"""Независимая сводка из Git без NumPy, CUDA и локальных карт."""

import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "docs/lab_evidence/dust2-field"
SITES = ("court", "vault")


def read(path):
    return json.loads(path.read_text())


def main():
    for i in [1, 2, 3]:
        root = DATA if i == 1 else DATA / f"round{i}"
        counts = [read(root / s / "benefit.json") for s in SITES]
        print("Серия", i, "· точные, грубые, точные вдали от станций")
        for k in counts[0]:
            if k == "pnp" or (k.startswith("pnp_") and k.endswith("_1")):
                print(
                    k,
                    *(
                        sum(v[k][t] for v in counts)
                        for t in ("correct", "gross", "remote")
                    ),
                )
        print("Направления", read(root / "paired.json")["direction_full_trees"])
    out = []
    for site in SITES:
        p = DATA / "round4" / site
        rows = read(p / "stream.json")["report"]
        live = read(p / "live.json")
        assert (
            live["frames"] == 1200
            and live["places"] == rows["rotate_single"]["accepted"]
        )
        assert live["max_delta"] < 1e-6
        for key in ("single", "graph", "veto"):
            actual = read(p / "recording.json")[key]
            method = "rotate_" + ("veto_graph" if key == "veto" else key)
            assert len(actual) == rows[method]["gross"]
        for v in rows.values():
            assert sum(v["pass"]) == v["correct"] <= v["inside"]
            assert sum(v["bad"]) == v["gross"]
        audits = [
            read(r / site / "audit.json")
            for r in (DATA, DATA / "round2", DATA / "round3", DATA / "round4")
        ]
        for j, audit in enumerate(audits):
            n = 2352 if j < 3 else 1200
            assert audit["probes"][:2] == [n, n]
            for k, tag in enumerate(["first_", "second_", "third_"][:j]):
                for batch in ["probes", "survey"]:
                    assert audit[tag + batch] == audits[k][batch]
        out.append(rows)
    print(
        "Серия 4 · внутри, верно, XY ≤25 см, грубые, выданы снаружи, медиана задержки"
    )
    for key in out[0]:
        if key.startswith("rotate_") or key in (
            "base_single",
            "turn_cover_single",
            "turn_cover_graph",
        ):
            print(
                key,
                *(
                    sum(r[key][k] for r in out)
                    for k in ("inside", "correct", "near", "gross", "outside_assigned")
                ),
                median(out[0][key]["delay"] + out[1][key]["delay"]),
            )


if __name__ == "__main__":
    main()
