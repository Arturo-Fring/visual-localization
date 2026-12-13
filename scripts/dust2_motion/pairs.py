"""Временные пары и необязательные замыкания по визуальному сходству."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from common import D, key


def pool_descriptors(features, *, legacy=False):
    # Усреднение локальных признаков и центрирование по коллекции для предложения пар.
    # Пустой кадр не должен превращать среднее по всей коллекции в NaN.
    valid = np.array([len(d) > 0 for _, d in features])
    if legacy:
        valid[:] = True
    if not valid.any():
        raise ValueError("Нет ни одного непустого дескриптора")
    pooled = np.zeros((len(features), 128), dtype="f")
    for i in np.flatnonzero(valid):
        pooled[i] = features[i][1].mean(0)
    pooled[valid] -= pooled[valid].mean(0)
    pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
    return pooled, valid


def main(tag, stride, loops):
    import torch

    cv2.setNumThreads(1)
    folder = "control_rgb" if tag == "control" else "rgb"
    ids = np.arange(0, len(list((D / folder).glob("*.png"))), stride)
    path = D / tag
    path.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        features = list(pool.map(lambda i: key(i, folder), ids))
    pooled, valid = pool_descriptors(
        features, legacy=os.getenv("MOTION_LEGACY_EMPTY") == "1"
    )
    pairs = set()
    for i, ranking in enumerate(np.argsort(-(pooled @ pooled.T), axis=1)):
        for j in range(i + 1, min(len(ids), i + 9)):
            pairs.add((i, j))
        for j in [int(j) for j in ranking if valid[i] and valid[j] and abs(j - i) > 10][
            :loops
        ]:
            pairs.add(tuple(sorted((i, j))))
    # Взаимные соседи и проверка отношения расстояний.
    n = max(len(d) for p, d in features)
    bank = torch.zeros((len(ids), n, 128), device="cuda", dtype=torch.float16)
    for i, (_, d) in enumerate(features):
        bank[i, : len(d)] = torch.from_numpy(d).cuda()
    output = {}
    pairs = np.array(sorted(pairs))
    for chunk in np.array_split(pairs, len(pairs) // 32 + 1):
        a, b = chunk.T
        score = bank[a] @ bank[b].transpose(1, 2)
        top, idx = score.max(2)
        back = score.argmax(1)
        good = back.gather(1, idx) == torch.arange(n, device="cuda")
        score.scatter_(2, idx[:, :, None], -1.0)
        good &= (1 - top) < 0.82**2 * (1 - score.amax(2))
        good &= top > 0.7
        idx = idx.cpu().numpy()
        good = good.cpu().numpy()
        for k, (i, j) in enumerate(chunk):
            rows = np.flatnonzero(good[k])
            if len(rows) >= 18:
                output[f"{ids[i]}_{ids[j]}"] = np.c_[rows, idx[k, rows]].astype(
                    "uint32"
                )
    print(tag, len(ids), len(pairs), len(output))
    np.savez(path / "matches.npz", ids=ids, **output)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
