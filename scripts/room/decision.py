"""Одна оценка пригодности для всех сенсоров. При отказе нет ни координат, ни места."""

import gzip
import json

import numpy as np
from room_data import ROOT
from scipy.special import expit

VARIANTS = (
    "global",
    "knn",
    "graph",
    "frame",
    "stream",
    "plain",
    "no_semantics",
    "no_time",
    "full",
)
COLUMNS = [
    "log_n",
    "err",
    "log_depth",
    "gap",
    "height",
    "area",
    "log_views",
    "ratio",
    "fraction",
    "age",
    "seconds",
    "appearance",
    "local",
    "semantic",
    "delta_speed",
    "delta_turn",
]


def records(mode, split):
    files = sorted((ROOT / "raw" / mode / split).glob("??.jsonl.gz"))
    assert len(files) == (1 if mode == "dust" else 25)
    for file in files:
        with gzip.open(file, "rt") as f:
            yield [json.loads(row) for row in f]


def features(rows, prev, dt, history):
    data = []
    for h in rows:
        other = [p for p in prev if h["site"] == p["site"]]
        if other:
            gap = np.linalg.norm(np.array([p["xy"] for p in other]) - h["xy"], axis=1)
            near = other[gap.argmin()]
            speed = min(10, gap.min() / dt)
            turn = min(10, abs(np.angle(np.exp(1j * (near["yaw"] - h["yaw"])))) / dt)
        else:
            speed = turn = 10
        data.append(
            [
                np.log(h["n"]),
                h["err"],
                np.log1p(h["spread"] * 100),
                h["gap"],
                h["height"],
                np.sqrt(h["area"]),
                np.log(h["views"]),
                h["ratio"],
                h["fraction"],
                h["age"],
                sum(history[: h["age"]]),
                h["salad"],
                h["local"],
                h["hist"],
                speed,
                turn,
            ]
        )
    return np.array(data).reshape(-1, len(COLUMNS))


def matrix(clip):
    prev = []
    history = []
    for frame in clip:
        dt = frame["dt"]
        history = [dt] + history[:2]
        yield features(frame["h"], prev, dt, history)
        prev = frame["h"]


def indices(variant):
    take = np.ones(len(COLUMNS), bool)
    if variant in ("frame", "global", "graph", "knn"):
        take[9:11] = False
    if variant in ("frame", "global", "graph", "knn", "no_time", "stream"):
        take[14:] = False
    if variant == "plain":
        take[11:14] = False
    if variant == "no_semantics":
        take[13] = False
    return take


def allowed(h, variant):
    if variant in ("frame", "global", "graph", "knn") and h["age"]:
        return False
    if variant == "global":
        return h["kind"] == "global"
    if variant in ("graph", "knn"):
        return h["kind"] in ("global", "cov" if variant == "graph" else "spatial")
    return True


def rank(rows, x, model, variant):
    w = model[variant]
    score = expit(w[0] + x @ w[1:])
    for j, h in enumerate(rows):
        if not allowed(h, variant):
            score[j] = 0
    return score


def answer(rows, score, threshold=0.9):
    if not len(rows) or score.max() < threshold:
        return None
    h = rows[int(score.argmax())]
    return {
        "site": h["site"],
        "xy": h["xy"],
        "yaw": h["yaw"],
        "key": h["ref"],
        "score": float(score.max()),
    }
