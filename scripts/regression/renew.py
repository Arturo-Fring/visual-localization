"""Повтор решений без повторного поиска. Новые пары только из RGB и карты."""

import cv2
import numpy as np
from passive import Observations, Passive, compact, rank
from sequence import OUT, build, read, save, stream


def replay(mode=True):
    from localize import verify
    from vision import features

    obs, w = Observations.load(OUT / "passive.npz")
    for name in ("studio", "hold", "new", "stairs01", "stairs04"):
        data = read(name)
        if name == "stairs01":
            obs, _ = build(data["site"])
        q = stream(name)
        for stride in [4, 1] if name == "studio" else [1]:
            run = Passive(obs, w, renew=mode)
            out = []
            for row in data["rows"][::stride]:
                gray = cv2.cvtColor(q.rgb(row["i"]), cv2.COLOR_BGR2GRAY)
                h, tr = run.decide(gray, None, rank(row["h"], w), data["dt"] * stride)
                if mode == "fallback" and h and tr["reason"] != "flow":
                    uv, d, _ = features(q, row["i"], "xfeat")
                    match = verify(obs.refs[h["j"]], uv, d, obs.K, h["rank"], h["sim"])
                    assert match and np.allclose(match["T"], h["T"], atol=1e-4)
                    run.state = (
                        gray,
                        dict(h, matches=match["matches"], ref=h["j"]),
                        uv,
                    )
                out.append([compact(h), tr["reason"], bool(h and h.get("renewed"))])
            save(("renew-" if mode is True else "fallback-") + name + str(stride), out)


def measure(prefix="renew"):
    from score import label, write
    from sequence_score import targets

    results = {}
    for name in ("studio", "hold", "new", "stairs01", "stairs04"):
        data = read(name)
        T, Q = targets(name, data, read(data["site"] + "-bank"))
        for stride in [4, 1] if name == "studio" else [1]:
            out = read(prefix + "-" + name + str(stride))
            rows = data["rows"][::stride]

            def score(h, q, T=T):
                if not h:
                    return [False, False, True, False]
                actual = T[h["j"]] @ h["T"]
                return [
                    *label(np.linalg.inv(q) @ actual),
                    False,
                    np.linalg.norm((actual - q)[:2, 3]) <= 0.5,
                ]

            old, new = np.array(
                [
                    [
                        score(r["answers"]["slow" if stride > 1 else "fresh"], q),
                        score(h, q),
                    ]
                    for r, (h, *_), q in zip(rows, out, Q[::stride], strict=True)
                ]
            ).transpose(1, 0, 2)
            fresh = np.array(
                [item[2] if len(item) > 2 else item[1] == "flow" for item in out]
            )
            results[name + str(stride)] = {
                "old": old.sum(0),
                "new": new.sum(0),
                "gain": (new[:, 0] & ~old[:, 0]).sum(),
                "loss": (old[:, 0] & ~new[:, 0]).sum(),
                "renewed": new[fresh].sum(0),
                "count": fresh.sum(),
            }
    print(results)
    write(prefix, results)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    import sys

    if "fallback" in sys.argv:
        replay("fallback")
        measure("fallback")
    else:
        replay()
        measure()
