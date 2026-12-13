"""Синтетическая чувствительность RGB-D. Это не модель конкретной камеры."""

import numpy as np
from room_data import SITES, inputs, source, store

for site in SITES:
    gen = np.random.default_rng(141226)
    dst = inputs("noisy", site)
    for f in sorted((source(site) / "depth").glob("?????.npy")):
        z = np.load(f).astype("f") * 0.001
        z *= 1.01 + 0.01 * gen.standard_normal(z.shape, dtype="f")
        z[gen.random(z.shape, dtype="f") < 0.05] = 0
        store(dst / "depth" / f.name, z)
