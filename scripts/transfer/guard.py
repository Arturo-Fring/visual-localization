"""Проверка конкурирующим местом без запоминания последнего адреса."""

import sys

import numpy as np
from adapt import BASE, context, read, target
from boundary import TAGS


def freeze():
    z = read(BASE / "dev")
    y = target(z)
    # Один голос на кадр. Используем худшую локальную поддержку среди точных решений.
    bound = np.where(y, z["x"][:, :, 18], np.inf).min(1)
    good = bound[np.isfinite(bound)]
    level = np.quantile(good, 0.05, method="lower")
    np.save(BASE / "limit.npy", level)
    print("dev", len(good), level)


def guard(split, root=BASE):
    h = root / split
    z = read(h)
    _, ref, aug = context(split, root)
    results = dict(np.load(h / "adapt.npz"))
    scores = dict(np.load(h / "scores.npz"))
    limit = np.load(BASE / "limit.npy")
    local = z["x"][:, :, 18]
    # Локальный максимум в радиусе определения грубой ошибки. Все карты конкурируют.
    # Одинаковые косинусы считаются совпадением с допуском округления float32.
    agree = local >= ref[:, None] - 1e-6
    constraints = {
        "support": local >= limit,
        "agree": agree,
        "guard": agree & (local >= limit),
    }
    for k in ("edge", "outside"):
        neg = aug[:, TAGS.index(k)].max(1)
        constraints["guard_" + k] = constraints["guard"] & (local >= neg[:, None])
    for key, sel in constraints.items():
        p = scores["graph"] * sel
        m = z["m"][np.arange(len(p)), p.argmax(1)]
        results[key] = np.c_[m[:, [1, 4, 2, 3, 0]], p.max(1)]
        scores[key] = p
    np.savez(h / "adapt.npz", **results)
    np.savez_compressed(h / "scores.npz", **scores)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        guard(sys.argv[1], BASE.parent / sys.argv[2] if len(sys.argv) > 2 else BASE)
