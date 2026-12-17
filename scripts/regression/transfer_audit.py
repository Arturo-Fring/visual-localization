"""После раскрытия. Возвращаем калиброванные повороты и двухпроходную карту ROOM."""

import json

import numpy as np
from acquire import O
from catalog import BASE
from localize import dictionary, vlad
from paired import attempt, banks, ref, sensors, winner
from sensors import B, Sensor
from vision import features


def drives():
    s = Sensor("office", True)
    s.base = BASE / "drives/office"
    s.files = sorted((s.base / "rgb").glob("*.png"))
    s.stream = "audit_studio"
    return {
        "studio": s,
        "office": Sensor("office", True),
        "office2": Sensor("office2", True),
        "hold": sensors()[2],
    }


def groups():
    g = banks()
    # Все опоры, для которых есть обе реконструкции ROOM.
    return {
        "joint": g["joint"],
        "target": g["target"],
        "room_first": np.arange(0, 1517, 2),
        "room_both": np.arange(0, 3034, 2),
    }


def replay(only=None):
    f, ex, _ = sensors()
    group = groups()
    base = group["joint"]
    ids = list(map(int, dict.fromkeys(np.concatenate(list(group.values())))))
    refs = {i: ref(f, ex, i) for i in ids}
    words = dictionary([refs[i] for i in base])
    index = np.stack([vlad(refs[i][3], words) for i in ids])
    part = {name: np.flatnonzero(np.isin(ids, v)) for name, v in group.items()}
    for name, q in drives().items():
        if only and name != only:
            continue
        if name == "hold":
            prior = json.loads((O / "trials.json").read_text())["rows"]
        if name in ("office", "office2"):
            prior = json.loads((B / (name + "-search-base.json")).read_text())["rows"]
        rows = []
        for k, i in enumerate(
            range(0, 1800, 4)
            if name == "studio"
            else range(450)
            if name == "hold"
            else q.queries()
        ):
            p, d, _seconds = features(q, i, "xfeat")
            score = index @ vlad(d, words)
            cache = {}
            if name == "hold":
                cache = {
                    e["id"]: e
                    for key in ("joint", "both", "target")
                    for e in prior[k]["trials"][key]
                }
            elif name != "studio":
                r = prior[k]
                assert i == r["i"]
                for j in r["attempts"]:
                    h = next((x for x in r["h"] if x["j"] == j), None)
                    cache[int(base[j])] = {"h": {**h, "j": int(base[j])} if h else None}
            row = {}
            for tag, sel in part.items():
                top = [ids[j] for j in sel[np.argsort(-score[sel])[:8]]]
                for j in top:
                    if j not in cache:
                        cache[j] = attempt(refs[j], p, d, q.K, "xfeat")
                h = winner([cache[j] for j in top])
                row[tag] = {
                    "top": top,
                    "h": {key: h[key] for key in ("j", "T", "score")} if h else None,
                }
            rows.append(row)
        (O / (name + "-transfer.json")).write_text(json.dumps(rows))
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    replay()
