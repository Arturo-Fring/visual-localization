"""Достройка точек. Центры новых станций не подставляются из плана."""

import json

import cv2
import numpy as np
from augment import triangulate
from common import key
from field_data import DIVISORS, Map, P
from strategy import METHODS


def build():
    m = Map()
    jobs = np.load(P / "actions.npz")
    received = np.load(P / "received.npz")
    angles = np.load(P / "features.npz")["angles"]
    rows = json.loads((P / "registration.json").read_text())
    context = [key(i) for i in m.ids[m.anchor]]
    for mode in METHODS:
        views = []
        cam = []
        rot = []
        ids = []
        order = []
        for k, ((_, a, b), files) in enumerate(
            zip(jobs[mode], received[mode], strict=True)
        ):
            if files[0] < 0:
                continue
            best = np.argmax([rows[i]["n"] for i in files])
            anchor = rows[files[best]]
            if not anchor["n"]:
                continue
            c = m.metric(anchor["center"])
            rotation = m.basis.T @ np.array(anchor["R"]).T
            for i, angle in zip(
                files, angles[[a, b]] - angles[[a, b][best]], strict=True
            ):
                cam.append(c)
                rot.append(cv2.Rodrigues(np.array([0.0, 0.0, angle]))[0] @ rotation)
                ids.append(i)
                order.append(k)
                with np.load(P / "survey_keys" / f"{i:05}.npz") as f:
                    views.append((f["p"], f["d"]))
        assert len(ids) > 0
        np.savez(P / f"poses_{mode}.npz", cam=cam, rot=rot, ids=ids, order=order)
        # Отдельная триангуляция каждого префикса. Более поздние кадры не помогают раннему бюджету.
        for divisor in DIVISORS:
            n = int((np.array(order) < len(jobs[mode]) // divisor).sum())
            if not n:
                np.savez(
                    P / f"new_{mode}_{divisor}.npz",
                    xyz=np.empty((0, 3)),
                    d=np.empty((0, 128)),
                )
                continue
            out = triangulate(
                m,
                np.vstack([cam[:n], m.xyz[m.anchor]]),
                np.concatenate([rot[:n], m.rot[m.anchor]]),
                views[:n] + context,
                ids[:n],
            )
            np.savez(P / f"new_{mode}_{divisor}.npz", **out)
            print(P, mode, divisor, n, len(out["xyz"]), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    build()
