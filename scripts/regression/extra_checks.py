"""Проверки разделения потоков, порогов и устойчивости на наклонной опоре."""

import json
from types import SimpleNamespace

import numpy as np
from acquire import O
from catalog import BUILDS
from check_joint import geometry
from decisions import projection
from paired import banks, sensors, winner
from profiles import CELL, auto, configured, profile_for, read
from route import Planner
from score import OUT, truth, write
from scores import label
from transfer_score import world


def ramps():
    ij = (18, 18)
    field = np.indices((37, 37))[0] - 18
    a = {"floor": 0.6 + field * CELL * np.tan(np.deg2rad(20))}
    data = {
        "dist": field * 0,
        "gap": field * 0,
        "rel": np.array([]),
        "i": np.array([], int),
        "j": np.array([], int),
    }
    h = auto(a, data, configured("wheel"))
    assert (
        h["reason"][ij] == 0 and auto(a, data, configured("joint"))["reason"][ij] == 2
    )
    P = np.eye(4)
    P[2, 3] = 1.15
    planner = SimpleNamespace(poses=[P], cc=h["reason"] == 0, cell=lambda xy: ij)
    pose = {"j": 0, "T": np.eye(4)}
    surface = {**a, "known": h["known"]}
    assert projection(planner, pose) == "height"
    assert projection(planner, pose, surface=surface) == "free"
    P[2, 3] += 2.8
    assert projection(planner, pose, surface=surface) == "height"
    assert (
        projection(planner, pose, surface={**surface, "known": field < 0}) == "unknown"
    )
    for sign in (-1, 1):
        a["floor"] = (field > 0) * sign * 0.4
        assert auto(a, data, configured("wheel"))["reason"][ij] in [2, 3]
    for key in BUILDS:
        assert configured(profile_for(key)) == read(key, "base")[1]["parameters"]


def replay():
    raw = json.loads((O / "trials.json").read_text())["rows"]
    c = json.loads((O / "cases.json").read_text())
    t, q = truth()
    stats = json.loads((OUT / "office.json").read_text())
    transfer = json.loads((O / "hold-transfer.json").read_text())
    shots = banks()
    assert len(set(shots["target"]) - set(shots["joint"])) == 40
    assert len(shots["balanced"]) == len(shots["joint"]) == 852
    try:
        sensors()[2].depth(0)
    except PermissionError:
        pass
    else:
        raise AssertionError
    truth_map = world("joint-office")
    plan = Planner(key="joint-office")
    for tag in raw[0]["trials"]:
        for i, r in enumerate(raw):
            entries = r["trials"][tag]
            assert len({x["id"] for x in entries}) == len(entries) == 8
            h = winner(entries)
            correct = bool(h and label(np.linalg.inv(q[i]) @ t[h["j"]] @ h["T"])[0])
            assert correct == c[i]["methods"][tag]["ok"]
            if tag in ("joint", "target"):
                h2 = transfer[i][tag]["h"]
                assert bool(h) == bool(h2)
                if h:
                    assert h["j"] == h2["j"]
                    np.testing.assert_allclose(h["T"], h2["T"])
    for tag, v in stats["metrics"].items():
        assert sum(u["methods"][tag]["ok"] for u in c) == v["ok"]
        assert sum(n for k, n in v.items() if k.startswith("stage_")) == 450
    # Журнал с привязкой к ошибке. Проверяем места и возможность старта в одной сети.
    out = []
    goal = int(read("joint-office", "base")[2]["centers"].shape[0] - 1)
    target = tuple(plan.g["centers"][goal])
    live = json.loads((O / "live.json").read_text())["rows"]
    full = json.loads((O / "full-search.json").read_text())
    for i, x in enumerate(c):
        row = {
            "frame": i,
            "world": x["world"],
            "axis": x["angle"],
            "M": x["M"],
            "oracle": x["oracle"],
            "flow": live[i]["route"],
            "pred": {},
        }
        for tag, v in x["methods"].items():
            row["pred"][tag] = [v["reason"], v["id"]]
        for tag in ["joint", "target"]:
            h = transfer[i][tag]["h"]
            ij = plan.cell((truth_map[1][h["j"]] @ h["T"])[:2, 3]) if h else None
            m = int(plan.g["labels"][ij]) if ij is not None else -1
            if tag == "joint":
                assert m == x["methods"]["joint"].get("predM", -1)
            row[tag] = [m, bool(ij is not None and plan.cc[ij] == plan.cc[target])]
        h = winner(full[i]["salad"])
        row["salad852"] = (
            [h["j"], label(np.linalg.inv(q[i]) @ t[h["j"]] @ h["T"])[0]]
            if h
            else [None, False]
        )
        out.append(row)
    path = OUT / "frames.jsonl"
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in out)
    )
    return {
        "goal": goal,
        "frames": len(out),
        "starts": {tag: sum(x[tag][1] for x in out) for tag in ["joint", "target"]},
    }


if __name__ == "__main__":
    geometry()
    ramps()
    write("checks", replay())
