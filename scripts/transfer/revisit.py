"""Досъёмка с относительным поворотом на станции. Только симулятор знает место съёмки."""

import sys

import cv2
import numpy as np
from workspace import ROOT, bind


def render(site, h, p):
    from raster import optical
    from render import camera

    cam = camera(site)
    actions = np.load(p / "actions.npz")
    frame = np.load(h / "frame.npz")
    data = np.load(p / "features.npz")
    angles = data["angles"]
    survey = np.load(ROOT / "atlas" / site / "eval/survey.npy")
    poses = []
    index = {}
    for mode in ("rotate", "turn_cover", "turn_random"):
        pairs = []
        for i, j, k in actions[mode]:
            a = i - int(data["grid"])
            assert a >= 0
            origin = survey[frame["ids"][a]]
            rot = frame["rot"][a]
            delta = angles[[j, k]] - np.arctan2(rot[1, 2], rot[0, 2])
            pairs.append([len(poses), len(poses) + 1])
            poses.extend([[*origin[:3], origin[3] + d, np.deg2rad(3)] for d in delta])
        index[mode] = pairs
    (p / "survey").mkdir(exist_ok=True)
    (p / "eval").mkdir(exist_ok=True)
    np.save(p / "eval/supplement.npy", poses)
    for i, pose in enumerate(poses):
        image, _ = cam.capture(np.array(pose[:3]), optical(*pose[3:]), False)
        if not cv2.imwrite(str(p / "survey" / f"{i:05}.png"), image[:, :, ::-1]):
            raise OSError(p)
    np.savez(p / "received.npz", **index)
    print(site, len(poses), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    version, site, action = sys.argv[1:]
    d, h, p = bind(version, site)
    if action == "render":
        render(site, h, p)
    elif action == "register":
        import register

        register.torch.set_num_threads(1)
        register.run()
    elif action == "expand":
        import expand

        expand.build()
