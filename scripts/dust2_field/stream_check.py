"""Граф, время сброса и конфликты. Траектории открываются только после вывода."""

import json

import numpy as np
from causal import MODES, Causal
from field_data import FINAL, METHODS, REPEAT, D, H, P
from localize import AtlasPlaces
from scipy import ndimage as nd
from tracker import replay


def infer():
    model = AtlasPlaces()
    parents = dict(np.load(REPEAT / D.name / "groups.npz"))
    base = json.loads((P / "base.json").read_text())
    out = {}
    for plan in ("base", *METHODS):
        rows = (
            base
            if plan == "base"
            else json.loads((P / f"rescue_{plan}_1.json").read_text())
        )
        for mode in MODES:
            track = Causal(model, parents, mode)
            pred = []
            for i, (r, s) in enumerate(zip(base, rows, strict=True)):
                if not i % 150:
                    track.reset()
                xy = track.step(r, s)
                pred.append([np.nan, np.nan] if xy is None else xy)
            a = np.array(pred)
            if mode == "graph":
                np.testing.assert_allclose(a, replay(model, rows, "graph"))
            out[plan + "_" + mode] = a
    np.savez(P / "sequences.npz", **out)


def score():
    model = AtlasPlaces()
    z = np.load(P / "eval/probes.npz")
    q = z["xy"]
    cells = tuple(model.m.cell(q).T)
    labels = model.z["labels"][cells]
    inside = labels >= 0
    comp, _ = nd.label(np.load(H / "eval/physical.npz")["code"] == 4)
    assert np.all(comp[cells] == np.bincount(comp.ravel())[1:].argmax() + 1)
    jump = np.linalg.norm(q[75::150] - q[74::150], axis=1) * z["scale"]
    assert np.all(jump[:6] > 2) and np.all(jump[6:] < 0.2)
    out = {}
    for k, p in np.load(P / "sequences.npz").items():
        d = np.linalg.norm(q - p, axis=1) * z["scale"]
        finite = np.isfinite(d)
        accepted = finite & (model.snap.query(np.nan_to_num(p))[0] <= 0.25)
        exact = accepted & (model.place(np.nan_to_num(p)) == labels)
        near = d <= 0.25
        gross = d > 2
        transient = np.zeros(len(d), bool)
        transient.reshape(-1, 150)[:6, 75:78] = True

        def by_pass(v):
            return v.reshape(-1, 150).sum(1).tolist()

        out[k] = {
            "correct": int(exact.sum()),
            "near": int(near.sum()),
            "gross": int(gross.sum()),
            "gross_steady": int((gross & ~transient).sum()),
            "accepted": int(accepted.sum()),
            "outside_assigned": int((accepted & ~inside).sum()),
            "gross_assigned": int((accepted & gross).sum()),
            "inside": int(inside.sum()),
            "pass": by_pass(exact),
            "bad": by_pass(gross),
            "delay": [
                int(np.r_[v[75:], True].argmax()) for v in near.reshape(-1, 150)[:6]
            ],
        }
    print(
        D.name,
        [
            (k, v["correct"], v["gross"], v["delay"])
            for k, v in out.items()
            if k.startswith("rotate_")
        ],
    )
    (P / "eval/stream.json").write_text(
        json.dumps({"jump_m": jump.tolist(), "report": out}, indent=2) + "\n"
    )


if __name__ == "__main__":
    assert FINAL
    infer()
    score()
