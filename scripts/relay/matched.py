"""Дополнительные контроли после вскрытия blind. Изменяем только оценки исходных ветвей."""

import json
from pathlib import Path

import cv2
import numpy as np
from decide import forward
from relations import pack
from summary import interval
from transport_diag import measure
from transport_report import outcomes
from transport_run import inputs, run, scenario
from visual import ROOT


def evaluate():
    env = scenario("blind")
    data = inputs("blind")
    seq = data[0]
    _, mask = pack(seq["h"], seq["lengths"])
    graph = dict(np.load(ROOT / "graph_blind.npz"))
    scores = np.load(ROOT / "scores_blind_both.npz")
    out = forward("blind", scores["unary"].mean(0), mask, graph)
    # Отдельный файл исключает перезапись замороженных оценок.
    tag = "blind_filter"
    np.savez(ROOT / f"scores_{tag}_both.npz", filter_union=out[None])
    for key in ("unary", "geometry", "space", "graph", "blind", "filter_union"):
        name = tag if key == "filter_union" else "blind"
        run(name, env, data, model=key, variant="matched_" + key, mode="fresh")
    # В условии разрыва имени нужен ровно тот же RGB.
    for key in ["filter_union"]:
        (ROOT / f"transport_{tag}_matched_{key}.npz").replace(
            ROOT / f"transport_blind_matched_{key}.npz"
        )


def report():
    dt = np.load(ROOT / "blind/dt.npy")
    meta = np.load(ROOT / "eval/blind.npz")
    a = measure("blind", "fresh")
    result = {}
    for key in ("unary", "geometry", "space", "graph", "blind", "filter_union"):
        v = measure("blind", "matched_" + key)
        result[key] = {
            "metrics": outcomes(v, dt, meta["kind"]),
            "delta": interval(a, v, meta["group"]),
        }
        print(
            key,
            list(result[key]["metrics"].values())[:5],
            result[key]["delta"]["observed"],
        )
    dest = Path("docs/lab_evidence/relay/matched.json")
    if dest.exists():
        assert json.loads(dest.read_text()) == result
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    evaluate()
    report()
