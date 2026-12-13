"""Оценщик и обучающая разметка dev. Адреса и контрольные позы недоступны на стадии решения."""

import numpy as np
from assess import fit
from control import align, survey_truth
from room_data import OLD, ROOT, SITES, source
from workspace import clips


class Labels:
    def __init__(self, mode, split):
        self.map = {}
        self.poses = {}
        self.grid = {}
        self.dust = mode == "dust"
        self.clips = (
            clips(split) if not self.dust else [[("court", i) for i in range(115)]]
        )
        for s in ["court"] if self.dust else SITES:
            r, t, ate = align(mode, s)
            self.map[s] = (r[:2, :2], t[:2], ate)
            if self.dust:
                self.poses[s] = np.load(source(s) / "eval/plan.npz")["queries"]
                h = OLD.parent / "dust2/topology/court"
            else:
                self.poses[s] = np.load(
                    (OLD if split == "dev" else ROOT) / split / s / "eval/poses.npy"
                )
                h = OLD / "finite/topology" / s
            f = np.load(h / "frame.npz")
            transform = fit(f["xyz"][:, :2], survey_truth(s)[f["ids"], :2])
            self.grid[s] = (
                *transform[:2],
                f["origin"],
                np.load(h / "regions.npz")["labels"],
            )

    def place(self, s, world):
        r, t, origin, lab = self.grid[s]
        a, b = np.rint(((world - t) @ r.T - origin) / 0.1).astype(int)
        return int(lab[a, b]) if 0 <= a < lab.shape[0] and 0 <= b < lab.shape[1] else -1

    def target(self, s, i):
        if s not in self.poses:
            return -1
        return self.place(s, self.poses[s][i, :2])

    def error(self, s, i, h):
        if h["site"] != s:
            return np.inf, -1
        r, t, _ = self.map[s]
        world = h["xy"] @ r + t
        return np.linalg.norm(world - self.poses[s][i, :2]), self.place(s, world)
