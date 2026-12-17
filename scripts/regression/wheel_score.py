"""Внешний пересчёт одних и тех же поз. Эталон никогда не входит в guide."""

import json
import sys
from collections import Counter

import numpy as np
from score import OUT, write
from wheel_map import ROOT, address, geometry, rig
from wheel_relay import CACHE, run


def blind():
    from assess_relay import ROOT as history
    from assess_relay import Audit

    a = np.load(history / "transport_blind_fresh.npz")
    valid = a["address"] >= 0
    check = Audit("blind", a["h"], np.ones(len(valid), int))
    d = check.err[valid]
    return {
        "n": len(valid),
        "xyz": (d <= 0.5).sum(),
        "far": (d > 2).sum(),
        "reject": (~valid).sum(),
        "address": (a["address"] == check.label).sum(),
        "stations": len(check.xyz),
    }


def known(ref):
    return {"P": ref, "C": np.zeros(len(ref), int)}


def score(data):
    q, ref = data["q"], data["ref"]
    display = np.load(ROOT / "eval/display.npz")
    near, aligned = display["near"], display["aligned"]
    checked = geometry("checked")
    ideal = known(ref)
    rotations = np.stack([rig(j * np.pi / 3, 0.27).T for j in range(6)])
    query = np.stack([rig(*v[3:5]) for v in q])
    relay = list(map(json.loads, (CACHE / "predictions.jsonl").open()))
    old = json.loads((ROOT / "answers.json").read_text())["rows"]
    versions = {"joint_original": old, "relay": relay}
    versions["joint"] = json.loads((ROOT / "answers_checked.json").read_text())["rows"]
    versions["known"] = list(map(json.loads, (ROOT / "eval/known.jsonl").open()))
    assert all(len(v) == len(q) for v in versions.values())
    top = np.array([v["top"] for v in old])
    eigen = np.load(CACHE / "pairs.npz")["view"]
    single = list(map(json.loads, (CACHE / "single.jsonl").open()))
    sample = json.loads((CACHE / "combinations.json").read_text())
    legacy = json.loads((CACHE / "legacy.json").read_text())
    assert len(sample) == len(single) == len(legacy) == len(q[::10])
    out = {"blind": blind()}
    metrics = [
        "n",
        "xyz",
        "angle",
        "ok",
        "gross",
        "far",
        "reject",
        "aligned",
        "address",
    ]

    def measure(i, h, m=checked):
        if not h:
            return Counter(n=1, reject=1)
        j = h["j"]
        s = j // 6
        X = rotations[j % 6] @ np.asarray(h["T"])[:3]
        delta = X[:, 3] - q[i, :3]
        d = np.linalg.norm(ref[s] + delta)
        a = np.degrees(
            np.arccos(np.clip((np.trace(query[i] @ X[:, :3]) - 1) / 2, -1, 1))
        )
        center = aligned[s] if m is checked else ref[s]
        return Counter(
            n=1,
            xyz=int(d <= 0.5),
            angle=int(a <= 20),
            ok=int(d <= 0.5 and a <= 20),
            gross=int(d > 2 or a > 60),
            far=int(d > 2),
            aligned=int(np.linalg.norm(center + delta) <= 0.5 and a <= 20),
            address=int(near[i] == address(h, m)),
        )

    def any_ok(i, hs):
        for h in hs:
            j = h["j"]
            X = rotations[j % 6] @ np.asarray(h["T"])[:3]
            if np.linalg.norm(ref[j // 6] + X[:, 3] - q[i, :3]) <= 0.5 and np.trace(
                query[i] @ X[:, :3]
            ) >= 1 + 2 * np.cos(np.deg2rad(20)):
                return 1
        return 0

    def pool(i):
        hs = relay[i]["h"]
        instant = [h for h in hs if not h["age"]]
        direct = [h for h in instant if not h["union"]]
        return {
            "joint": old[i]["h"],
            "direct": direct,
            "union_included": instant,
            "lk_included": hs,
        }

    for name, mask in [
        ("random", q[:, 5] == 0),
        ("pair", q[:, 5] == 1),
        ("drive", q[:, 5] >= 2),
    ]:
        group = out[name] = {}
        ids = np.flatnonzero(mask)
        for tag, views in [
            ("vlad8", top),
            ("eigen8", eigen[:, :8]),
            ("eigen20", eigen),
        ]:
            v = views[ids]
            d = np.linalg.norm(ref[v // 6] - q[ids, None, :3], axis=2)
            cos = np.cos(q[ids, None, 3] - v % 6 * np.pi / 3) * np.cos(
                q[ids, None, 4]
            ) * np.cos(0.27) + np.sin(q[ids, None, 4]) * np.sin(0.27)
            group[tag] = np.any((d <= 2) & (cos >= np.cos(np.pi / 4)), axis=1).sum()
        totals = {}

        def add(key, i, h, m=checked, totals=totals):
            totals.setdefault(key, Counter(dict.fromkeys(metrics, 0))).update(
                measure(i, h, m)
            )

        available = Counter()
        miss = Counter()
        for i in ids:
            for tag, rows in versions.items():
                add(tag, i, rows[i]["fresh"], ideal if tag == "known" else checked)
            for tag, hs in pool(i).items():
                available[tag] += any_ok(i, hs)
            add("joint_single", i, old[i]["single"])
            fresh = relay[i]
            h = fresh["fresh"]
            if h:
                j = h["j"] // 6
                node = address(h, checked)
                if node != near[i]:
                    if checked["C"][j] != checked["C"][near[i]]:
                        miss["other_component"] += 1
                    elif address(h, ideal) == near[i]:
                        miss["internal_geometry"] += 1
                    else:
                        miss["pose_or_boundary"] += 1
            hs = fresh["h"]
            leader = max(hs, key=lambda h: h["score"], default=None)
            add(
                "before_transport",
                i,
                leader if leader and leader["score"] >= 0 else None,
            )
            if fresh["reason"] == "transport":
                add("transport_only", i, fresh["fresh"])
            if i % 10:
                continue
            ls = legacy[i // 10]
            for tag, hs in {
                **sample[i // 10],
                **pool(i),
                "anchor": ls["anchor"],
                "room": ls["room"],
            }.items():
                winner = max(hs, key=lambda h: h["n"], default=None)
                add("sample_" + tag, i, winner)
                totals["sample_" + tag]["oracle"] += any_ok(i, hs)
            add("sample_anchor_supported", i, ls.get("volume"))
            best = max(ls["room"], key=lambda h: h["score"], default=None)
            add("sample_room_plain", i, best if best and best["score"] >= 0.9 else None)
            add("sample_fresh", i, fresh["fresh"])
            add("sample_relay_reset", i, single[i // 10]["fresh"])
            add("sample_joint_reset", i, versions["joint"][i]["single"])
        group.update(totals, available=available, wrong_address=miss)
        print(name, group["relay"], available, flush=True)

    print(
        {
            k: (v.get("oracle"), v["ok"], v["gross"])
            for k, v in out["drive"].items()
            if isinstance(v, dict) and "ok" in v
        }
    )
    return out


if __name__ == "__main__":
    data = np.load(ROOT / "eval/input.npz")
    if "known" in sys.argv:
        run(known(data["ref"]), "../eval/known")
    elif "check" in sys.argv:
        from wheel_relay import Wheel, WheelFresh

        truth = json.loads((OUT / "wheel_relay.json").read_text())
        assert score(data) == truth
        assert truth["blind"]["xyz"] == 8200
        assert truth["drive"]["joint_original"]["ok"] == 1204
        guide = WheelFresh()
        assert guide.step(Wheel(True).rgb(8), 0.72, 442)["start"] == 538
        guide.reset()
        assert (
            guide.step(np.zeros((360, 480, 3), np.uint8), 0.72, 442)["reason"]
            == "unknown"
        )
        print("Проверены старый blind, Wheel, новый запуск по RGB и отказ")
    else:
        write("wheel_relay", score(data))
