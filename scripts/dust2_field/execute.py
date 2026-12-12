"""Исполнение зафиксированного задания симулятором. Отказ не даёт новой попытки."""

import numpy as np
from field_data import H, Map, P
from strategy import METHODS


def plan():
    tab = np.load(P / "features.npz")
    actions = np.load(P / "actions.npz")
    cfg = np.load(H / "eval/physical.npz")
    m = Map()
    cam = []
    index = {}
    success = {}
    for mode in METHODS:
        mapping = np.full((len(actions[mode]), 2), -1)
        for k, (i, j, l) in enumerate(actions[mode]):
            xy = tab["centers"][i, :2]
            ij = tuple(m.cell(xy))
            if cfg["code"][ij] != 4:
                continue
            world = xy @ cfg["rot"] * cfg["scale"] + cfg["translation"]
            yaw = tab["angles"][[j, l]] + np.arctan2(cfg["rot"][0, 1], cfg["rot"][0, 0])
            for side, b in enumerate(yaw):
                mapping[k, side] = len(cam)
                cam.append([*world, cfg["floor"][ij] + 0.55, b, np.deg2rad(3)])
        index[mode] = mapping
        success[mode] = int((mapping[:, 0] >= 0).sum())
    np.savez(P / "eval/survey.npz", poses=cam, stress=np.zeros(len(cam), bool))
    # В банк возвращаются номера полученных кадров. Истинных координат здесь нет.
    np.savez(P / "received.npz", **index)
    print(P, success)


if __name__ == "__main__":
    plan()
