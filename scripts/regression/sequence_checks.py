"""Проверки режима RGB, физического старта и парного переноса на Studio."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from evaluate import align
from factors import check
from passive import Guided, compact, select
from places_eval import place
from route import CELL, Planner
from score import pair, write
from sequence import OUT, WEIGHTS, read, stream
from sequence_score import targets
from transfer_score import world


def frequency():
    root = Path(".lab/relay")
    bank = np.load(root / "room_rooms.npz")
    H = world("office")[0]
    A = np.linalg.inv(world("joint-office")[0])
    plan = Planner(key="joint-office")
    Q = targets("studio", read("studio"), read("office-bank"))[1][::4]
    labels = np.array([place(plan, (A @ q)[:2, 3]) for q in Q])
    answer = {}
    from decide import methods
    from relations import pack

    def evaluate(key, h, valid):
        j = h[:, 0].astype(int)
        xy = (bank["cams"][j, :2] + h[:, 3:5]) @ H[:2, :2].T + H[:2, 3]
        err = np.linalg.norm(xy - Q[:, :2, 3], axis=1)
        err[bank["site"][j] != 0] = np.inf
        good = valid & (err <= 0.5)
        pred = np.array([place(plan, A[:2, :2] @ p + A[:2, 3]) for p in xy])
        match = valid & (bank["site"][j] == 0) & (pred == labels) & (labels >= 0)
        answer[key] = {
            "xy05": good.sum(),
            "gross": (valid & (err > 2)).sum(),
            "reject": (~valid).sum(),
            "M": match.sum(),
            "eligible": (labels >= 0).sum(),
        }
        return good

    results = []
    for tag, stride in [("-2hz", 1), ("", 4)]:
        row = np.load(root / f"transport_room-office{tag}_fresh.npz")
        results.append(
            evaluate(str(stride * 2), row["h"][::stride], row["address"][::stride] >= 0)
        )
    name = "room-office-2hz"
    data = np.load(root / f"seq_{name}.npz")
    packed, _ = pack(data["h"], data["lengths"])
    for key, (idx, value) in methods(name).items():
        if key in (
            "count",
            "frame",
            "plain",
            "fusion",
            "unary",
            "time",
            "graph",
            "filter_union",
        ):
            evaluate(key, packed[np.arange(len(idx)), idx], (idx >= 0) & (value >= 0))
    answer["change"] = pair(*results)
    assert answer["8"]["xy05"] == 441 and answer["8"]["M"] == 425
    return answer


def check_stream():
    live = read("live")
    data = read("new")
    m = read("office-bank")
    P = np.asarray(m["P"])
    W = world("joint-office")[0]
    _T, Q = targets("new", data, m)
    plan = Planner(key="joint-office")
    labels = np.array([place(plan, q[:2, 3]) for q in np.linalg.inv(W) @ Q])
    rows = live.pop("rows")
    assert len(rows) == 450 and not (
        set(m["hashes"]) & {r["sha"] for r in data["rows"]}
    )
    for a, r in zip(rows, data["rows"], strict=True):
        assert (
            a["pose"] == r["answers"]["fresh"] and a["reason"] == r["trace"]["reason"]
        )
    path = rows[11]
    cells = np.array(path["ij"])
    assert (np.abs(np.diff(cells, axis=0)).sum(1) == 1).all()
    edges = {tuple(sorted(e)) for e in plan.g["edges"]}
    assert all(
        tuple(sorted(e)) in edges
        for e in zip(path["top"][:-1], path["top"][1:], strict=True)
    )
    assert path["place"] == labels[11] and path["goal"] == 170
    assert np.array_equal(cells[-1], plan.g["centers"][170])
    assert np.isclose(path["meters"], (len(cells) - 1) * CELL)
    assert plan.g["mask"][tuple(cells.T)].all()
    result = np.array([a["place"] if a["place"] is not None else -1 for a in rows])
    ms = [a["ms"] for a in rows]
    valid = result >= 0
    exact = valid & (labels == result)
    info = {}
    for h in data["rows"][274]["h"]:
        E = np.linalg.inv(Q[274]) @ W @ P[h["j"]] @ h["T"]
        info[str(h["j"])] = {
            "n": h["n"],
            "err": h["err"],
            "score": h["score"],
            "photo": h["photo"],
            "logit": h["logit"],
            "distance": np.linalg.norm(E[:3, 3]),
        }
    live.update(
        M=exact.sum(),
        wrong=(valid & ~exact).sum(),
        status=Counter(a["support"] for a in rows),
        first_ms=ms[0],
        latency_ms=np.percentile(ms, [50, 90, 99]),
        mean_ms=np.mean(ms),
        path={k: path[k] for k in ("place", "goal", "meters", "top")},
        example274=info,
        query_digest=hashlib.sha256(
            "".join(r["sha"] for r in data["rows"]).encode()
        ).hexdigest(),
        weight_sha=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    )
    return live


def interruptions():
    model = Guided(OUT / "passive.npz").model
    f = stream("new")
    foreign = stream("stairs01")
    out = {}
    for tag in ["dark", "foreign"]:
        episodes = []
        for i in range(20, 421, 50):
            model.reset()
            for k in range(i - 6, i):
                model.step(f.rgb(k), 0.5)
            answers = []
            for j in range(5):
                rgb = (
                    np.zeros((360, 480, 3), np.uint8)
                    if tag == "dark"
                    else foreign.rgb(i + j)
                )
                answers.append(compact(model.step(rgb, 0.5)[0]))
            back = [compact(model.step(f.rgb(k), 0.5)[0]) for k in range(i + 5, i + 15)]
            episodes.append([i, answers, back])
        out[tag] = episodes
    from sequence import save

    save("interruptions", out)


def recover():
    data = read("new")
    m = read("office-bank")
    Q = targets("new", data, m)[1]
    W = world("joint-office")[0] @ np.asarray(m["P"])
    from score import label

    out = {}
    for key, episodes in read("interruptions").items():
        delays = []
        for i, _, back in episodes:
            delays.append(
                next(
                    (
                        k * 0.5
                        for k, h in enumerate(back)
                        if h
                        and label(np.linalg.inv(Q[i + 5 + k]) @ W[h["j"]] @ h["T"])[0]
                    ),
                    None,
                )
            )
        out[key] = {
            "false": sum(h is not None for _, seq, _ in episodes for h in seq),
            "delays": delays,
        }
    return out


def links():
    from score import label

    out = {}
    for name in ("stairs01", "stairs04"):
        a, b = [read(tag + "-" + name) for tag in ("split", "joined")]
        info, other = [read(tag + "-bank") for tag in ("split", "joined")]
        for k in ("ids", "sessions", "hashes", "K"):
            assert info[k] == other[k]
        T, Q = targets("split-" + name, a, info)
        left, right = [], []
        for l, r, q in zip(a["rows"], b["rows"], Q, strict=True):
            for field in ("sha", "top", "h"):
                assert l[field] == r[field]
            for row, values in ((l, left), (r, right)):
                h = row["answers"]["fresh"]
                values.append(
                    -1
                    if h is None
                    else int(label(np.linalg.inv(q) @ T[h["j"]] @ h["T"])[0])
                )
        x, y = np.array(left), np.array(right)
        out[name] = {
            "fixed": ((x == 0) & (y == 1)).sum(),
            "spoiled": ((x == 1) & (y == 0)).sum(),
            "recovered": ((x < 0) & (y == 1)).sum(),
            "lost": ((x == 1) & (y < 0)).sum(),
        }
    return out


def checks():
    assert check() < 1e-7
    model = Guided(OUT / "passive.npz").model
    h = {"j": 0, "logit": 5, "T": np.eye(4)}
    other = {**h, "T": np.eye(4)}
    other["T"][0, 3] = 3
    assert select(model.bank, [h, other]) == (None, "ambiguous")
    model.confirmed = True
    model.state = (None, h, None)
    assert model.decide(None, None, [], 2)[0] is None and model.state is None
    for name in ("stairs01", "global_query", "new"):
        try:
            stream(name).depth(0)
        except PermissionError:
            continue
        raise AssertionError(name)
    stages = json.loads(Path("docs/lab_evidence/regression/sequence.json").read_text())
    for name in ("new", "stairs01", "stairs04", "global_query"):
        assert not stages[name]["duplicate"]
    assert stages["new"]["methods"]["fresh"]["ok"] >= 385
    assert stages["new"]["methods"]["fresh"]["gross"] == 0
    assert stages["new"]["methods"]["fresh"]["M"] >= 371
    stairs = read("stairs02-bank")
    P = np.array(stairs["P"])
    assert len(set(stairs["components"])) == 1
    T = targets("stairs01", read("stairs01"), stairs)[0]
    drift = np.linalg.norm((align(P, T) - T)[:, :3, 3], axis=1)
    result = {
        "links": links(),
        "relay": frequency(),
        "stream": check_stream(),
        "outages": recover(),
        "stairs_cm": np.percentile(drift * 100, [50, 90]),
    }
    print("Проверены частота, общие гипотезы, все RGB-решения и путь M106 → M170.")
    write("stream", result)


if __name__ == "__main__":
    (interruptions if sys.argv[1] == "interrupt" else checks)()
