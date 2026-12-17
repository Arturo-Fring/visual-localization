"""Проверка сходимости и веса повторно использованных измерений."""

import time

import numpy as np
from acquire import O
from bundle import optimize
from infer import Policy
from sensors import B

for site in ["office", "apartment_0", "chess", "1_room"]:
    g = Policy(B / site)
    m = g.map
    for _, _, h in g.links.edges(data=True):
        h["T"] = np.array(h["T"])
    roots = [
        int(np.where(m["component"] == k)[0][0]) for k in np.unique(m["component"])
    ]
    # Один и тот же старт PGO и те же треки. Восстанавливаем начальные XYZ из пикселей и Z.
    obs = m["obs"]
    i, j = obs[:, :2].astype(int).T
    p = np.c_[obs[:, 2:4], np.ones(len(obs))] @ np.linalg.inv(m["K"]).T * obs[:, 4:]
    x = np.zeros_like(m["xyz"])
    np.add.at(
        x, j, (m["poses"][i, :3, :3] @ p[:, :, None])[:, :, 0] + m["poses"][i, :3, 3]
    )
    x /= np.bincount(j)[:, None]
    data = {}
    for tag, w, n in [
        ("repeat", 1, 8),
        ("long", 1, 32),
        ("weak", 0.0625, 32),
        ("edge", 0, 32),
    ]:
        trace = []
        tic = time.perf_counter()
        P, _ = optimize(
            g.links,
            m["poses"],
            m["K"],
            roots,
            obs if w else None,
            x if w else None,
            iterations=n,
            track_weight=w,
            trace=trace,
        )
        data[tag] = P
        data[tag + "_trace"] = np.array(trace)
        data[tag + "_sec"] = time.perf_counter() - tic
        print(site, tag, len(trace), trace[-1], data[tag + "_sec"], flush=True)
        if tag == "repeat":
            np.testing.assert_allclose(P, m["ba"], atol=1e-5)
    np.savez(O / (site + "-ba.npz"), **data)
