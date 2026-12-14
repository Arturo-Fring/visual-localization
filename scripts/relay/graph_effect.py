"""Разделяем адресацию, согласование поз и обмен сообщениями на открытой серии."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from atlas_links import atlas
from consensus import nearest
from decide import utility
from transport import Surface
from transport_run import inputs, run
from visual import ROOT, Pose

TAG = "blind_12"
OUT = Path("docs/lab_evidence/relay/graph_effect.json")


def isolated():
    # Только локальные базисы. Ветка продолжения всё ещё видит свою поверхность.
    cv2.setNumThreads(1)
    data = inputs(TAG)
    assert np.all(data[0]["h"][:, 2] == 0)
    local = [{i: Pose()} for i in range(950)]
    run(
        TAG,
        (Surface(local), local),
        data,
        model="unary",
        variant="isolated",
        mode="fresh",
    )


def addresses():
    """Один и тот же принятый поток поз. Никаких изменений предыстории и отказов."""
    log = dict(np.load(ROOT / "transport_blind_12_isolated.npz"))
    seq = dict(np.load(ROOT / "seq_blind_12.npz"))
    scores = utility(np.load(ROOT / "scores_blind_12_both.npz")["unary"].mean(0))
    keep = log["address"] >= 0
    assert np.all(log["h"][keep, 0] == log["address"][keep])
    assert not seq["h"][:, 2].any()
    assert len(keep) == len(seq["dt"]) == 8640
    # Сильный контроль без рёбер. Расстояния до центров известны в локальных
    # базисах самих PnP. При отсутствии допустимых PnP остаётся адрес трека.
    local = log["address"].copy()
    offsets = np.r_[0, seq["lengths"].cumsum()]
    for i in np.flatnonzero(keep):
        h = seq["h"][offsets[i] : offsets[i + 1]]
        choices = h[scores[i, : len(h)] >= 0]
        if len(choices):
            local[i] = choices[np.argmin(np.linalg.norm(choices[:, 3:6], axis=1)), 0]
    result = {"anchor": log["address"], "closest_pnp": local}
    for mode in ("all", "base", "photo", "closure"):
        g = atlas(mode)
        out = np.full(len(keep), -1)
        out[keep] = [nearest(g, int(x[0]), x[3:6]) for x in log["h"][keep]]
        result[mode] = out
    return result


def missing(labels, predictions):
    """Что мог бы выбрать даже безошибочный селектор имеющихся опор."""
    seq = np.load(ROOT / "seq_blind_12.npz")
    views = np.load(ROOT / "matches/blind.npz")["view"]
    rows = np.repeat(np.arange(len(labels)), seq["lengths"])
    found = np.zeros(len(labels), dtype=bool)
    np.logical_or.at(found, rows, seq["h"][:, 0] == labels[rows])
    anchor = predictions["anchor"]
    valid = anchor >= 0
    exact = predictions["closure"] == labels
    control = predictions["closest_pnp"] == labels
    available = found | (anchor == labels)
    assert not np.any(control & ~available)
    top = (views // 6 == labels[:, None]).any(axis=1)
    result = {
        "accepted": int(valid.sum()),
        "fixed": int((exact & ~control).sum()),
        "lost": int((control & ~exact).sum()),
    }
    for key, mask in (
        ("no_pnp_or_anchor", ~available),
        ("outside_top20", ~top),
        ("outside_both", ~available & ~top),
    ):
        result[key] = {
            "accepted": int((valid & mask).sum()),
            "correct": int((exact & mask).sum()),
        }
    print(result)
    return result


def compare():
    predictions = addresses()
    # Разметка подключается только к готовым решениям.
    from assess_relay import Audit
    from summary import interval
    from transport_diag import measure
    from transport_report import stats

    ref = measure(TAG, "isolated")
    keep = ref["accepted"]
    saved = np.load(ROOT / "transport_blind_12_isolated.npz")
    labels = Audit(TAG, saved["h"][keep], keep.astype(int)).label
    groups = np.load(ROOT / "eval/blind.npz")["group"]
    methods = {}
    for key, ids in predictions.items():
        np.testing.assert_array_equal(ids >= 0, keep)
        methods[key] = dict(ref, address=ids == labels)
    np.testing.assert_array_equal(methods["anchor"]["address"], ref["address"])
    methods.update(
        linked=measure(TAG, "direct12"),
        pooled=measure("blind", "matched_unary"),
        filter=measure("blind", "matched_filter_union"),
        time=measure("blind", "fresh"),
    )
    table = {k: stats(v) for k, v in methods.items()}
    for key, row in table.items():
        print(key, row)
    differences = {}
    for first, second in (
        ("closure", "anchor"),
        ("closure", "closest_pnp"),
        ("closure", "base"),
        ("closure", "photo"),
        ("linked", "closure"),
        ("pooled", "linked"),
        ("time", "pooled"),
        ("time", "filter"),
        ("time", "closest_pnp"),
    ):
        a, b = methods[first], methods[second]
        both = a["accepted"] & b["accepted"]
        diff = interval(a, b, groups)
        diff["both"] = int(both.sum())
        for key in ("address", "gross"):
            diff[key + "_shared"] = [int((both & x[key]).sum()) for x in (a, b)]
            diff[key + "_exclusive"] = [int((~both & x[key]).sum()) for x in (a, b)]
        differences[first + "-" + second] = diff
        print(first, second, diff["observed"], diff["ci"])
    result = {
        "frames": len(keep),
        "support": missing(labels, predictions),
        "delta_order": ["utility", "correct", "address", "gross"],
        "metrics": table,
        "deltas": differences,
    }
    if OUT.exists():
        assert json.loads(OUT.read_text()) == result
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        isolated()
    elif sys.argv[1:] != ["check"]:
        raise SystemExit("run | check")
    compare()
