"""Приращение точности и ложные срабатывания при одинаковом числе попыток."""

import json

import numpy as np
from field_data import DIVISORS, N_DIR, RINGS, D, Map, P
from learn import predictions
from strategy import METHODS


def score():
    data = np.load(P / "eval/probes.npz")
    q = data["xy"]
    scale = data["scale"]
    limit = RINGS * N_DIR
    far = np.load(P / "eval/separation.npy") >= 0.3
    m = Map()
    old = m.xyz[m.anchor, :2]
    sim = np.load(P / "similarity.npy")
    extra = np.load(P / "salad.npy") @ np.load(P / "survey_salad.npy").T
    out = {}
    errors = {}

    def record(k, p):
        d = np.linalg.norm(q - p, axis=1) * scale
        ok = d <= 0.25
        bad = d > 2

        # Для бутстрепа позиции с поворотами и записи остаются целыми.
        def blocks(v):
            return np.r_[
                v[:limit].reshape(-1, N_DIR).sum(1), v[limit:].reshape(-1, 150).sum(1)
            ].tolist()

        errors[k] = d
        out[k] = {
            "correct": int(ok.sum()),
            "gross": int(bad.sum()),
            "accepted": int(np.isfinite(d).sum()),
            "remote": int((ok & far).sum()),
            "by_block": blocks(ok),
            "bad_block": blocks(bad),
            "within_1m": int((d <= 1).sum()),
        }

    record("pnp", predictions(json.loads((P / "base.json").read_text()), D.name))
    record("salad", old[sim.argmax(1)])
    actions = np.load(P / "actions.npz")
    for mode in METHODS:
        views = np.load(P / f"poses_{mode}.npz")
        for div in DIVISORS:
            selected = views["order"] < len(actions[mode]) // div
            xy = np.vstack([old, views["cam"][selected, :2]])
            scores = np.hstack([sim, extra[:, views["ids"][selected]]])
            record(f"salad_{mode}_{div}", xy[scores.argmax(1)])
            record(
                f"pnp_{mode}_{div}",
                predictions(
                    json.loads((P / f"rescue_{mode}_{div}.json").read_text()), D.name
                ),
            )
    (P / "eval/benefit.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez(P / "eval/errors.npz", **errors)
    for k in ("pnp", "salad"):
        print(
            D.name,
            k,
            out[k]["correct"],
            out[k]["gross"],
            [
                (
                    t,
                    [
                        out[f"{k}_{t}_{div}"]["correct"] - out[k]["correct"]
                        for div in reversed(DIVISORS)
                    ],
                    out[f"{k}_{t}_1"]["gross"],
                )
                for t in METHODS
            ],
        )


if __name__ == "__main__":
    score()
