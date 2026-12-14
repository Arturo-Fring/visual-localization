"""Политики публикации адреса для неполного банка панорам. Не меняют внутренний трекер."""

import numpy as np
from transport import distance


class Acquisition:
    def __init__(self, graph, policy):
        if policy not in ("spatial", "temporal", "open"):
            raise ValueError(policy)
        self.graph = graph
        self.policy = policy
        self.reset()

    def reset(self):
        self.prev = None
        self.fresh = False
        self.active = False

    def step(self, pose, h, score, dt):
        if pose is None:
            self.reset()
            return False
        linked = (
            self.prev is not None and distance(self.graph, self.prev, pose) <= 0.5 + dt
        )
        # Несколько ветвей PnP из одной станции образуют одно свидетельство.
        # Объединённое решение не является независимым голосом.
        stations = set()
        fresh = False
        for row, value in zip(h, score, strict=True):
            if value < 0 or distance(self.graph, pose, row) > 0.5:
                continue
            if row[2] == 0:
                stations.add(int(row[0]))
            if row[22] == 0:
                fresh = True
        if self.policy == "spatial":
            acquired = len(stations) >= 2
        elif self.policy == "temporal":
            acquired = linked and (self.fresh or fresh)
        else:
            acquired = True
        self.active = bool(acquired or (linked and self.active))
        self.prev = pose.copy()
        self.fresh = fresh
        return self.active


def mask_graph(g, keep):
    return [
        {j: r for j, r in row.items() if j == i or (keep[i] and keep[j])}
        for i, row in enumerate(g)
    ]


def policies(tag):
    from atlas_links import atlas
    from decide import utility
    from visual import ROOT

    g = atlas("closure")
    if tag != "blind":
        g = mask_graph(
            g,
            np.load(ROOT / ("available.npy" if tag == "cut" else "available_east.npy")),
        )
    seq = dict(np.load(ROOT / f"seq_{tag}.npz"))
    score = utility(np.load(ROOT / f"scores_{tag}_both.npz")["time"].mean(0))
    log = dict(np.load(ROOT / f"transport_{tag}_fresh.npz"))
    offsets = np.r_[0, np.cumsum(seq["lengths"])]
    result = {}
    for policy in ("open", "spatial", "temporal"):
        gate = Acquisition(g, policy)
        mask = np.zeros(len(seq["dt"]), bool)
        for i, dt in enumerate(seq["dt"]):
            pose = log["h"][i] if log["address"][i] >= 0 else None
            h = seq["h"][offsets[i] : offsets[i + 1]]
            mask[i] = gate.step(pose, h, score[i, : len(h)], dt)
        result[policy] = mask
    np.testing.assert_array_equal(result["open"], log["address"] >= 0)
    return result


def audit(tag):
    from assess_relay import Audit
    from scipy.spatial import cKDTree
    from visual import ROOT

    masks = policies(tag)
    keep = (
        np.ones(950, bool)
        if tag == "blind"
        else np.load(ROOT / ("available.npy" if tag == "cut" else "available_east.npy"))
    )
    log = dict(np.load(ROOT / f"transport_{tag}_fresh.npz"))
    a = Audit("blind", log["h"], np.ones(len(log["h"]), int))
    d, _ = cKDTree(a.xyz[keep]).query(a.q[:, :3])
    covered = keep[a.label]
    out = {}
    for k, m in masks.items():
        right = m & (a.err <= 0.5)
        gross = m & (a.err > 2)
        out[k] = {
            "covered": int(covered.sum()),
            "correct": int(sum(covered & right)),
            "place": int(sum(covered & m & (log["address"] == a.label))),
            "gross": int(sum(covered & gross)),
            "refused": int(sum(~m & covered)),
            "remote": int(sum(d > 10)),
            "emitted_remote": int(sum(m & (d > 10))),
            "gross_remote": int(sum(gross & (d > 10))),
            "correct_remote": int(sum(right & (d > 10))),
            "gross_far": int(sum(gross & (d > 4))),
            "first_correct_covered": int(sum((covered & right)[96::96])),
            "starts_covered": int(sum(covered[96::96])),
        }
    print(tag, out, flush=True)
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    result = {k: audit(k) for k in sys.argv[1:]}
    if set(result) == {"cut", "blind", "east"}:
        path = Path("docs/lab_evidence/relay/acquisition.json")
        if path.exists():
            assert json.loads(path.read_text()) == result
        else:
            path.write_text(json.dumps(result, indent=2) + "\n")
