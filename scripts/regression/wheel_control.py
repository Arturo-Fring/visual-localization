"""Независимый контроль прямых физических связей в исходной сцене Blender."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dust2_study"))
from wheel import LAB, OUT, np, scene_trees
from wheel_links import test

root = LAB / ".lab/survey_lab/joint/wheel"
world, visible, trees, g, _ = scene_trees(OUT / "wheel-linked.json")
data = np.load(root / "eval/input.npz")
p = np.array([g["vertices"][key] for key in data["station"]])
s = np.load(root / "support.npz")
reasons = []
for a, b in s["pairs"]:
    _, reason = test(p[a], p[b], world, visible, trees)
    reasons.append(reason or "ok")
np.savez(root / "eval/controls.npz", pairs=s["pairs"], reasons=reasons)
print(Counter(reasons))
