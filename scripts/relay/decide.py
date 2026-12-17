"""Выбор и отказ. Никаких контрольных поз в признаках, сети или фильтре."""

import sys

import numpy as np
from relations import pack, reset
from visual import ROOT


def predict(name, prefix):
    import torch
    from learn import Network, inputs, subset, tensors

    torch.set_num_threads(3)
    x = inputs(name)
    answers = {}
    with torch.inference_mode():
        for mode in ("geometry", "unary", "blind", "space", "time", "graph"):
            nets = []
            for seed in [410, 411, 412]:
                net = Network(mode)
                net.load_state_dict(
                    torch.load(
                        ROOT / f"{prefix}_{mode}_{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                nets.append(net.eval())
            chunks = []
            for i in range(0, len(x["x"]), 256):
                data = subset(
                    tensors({k: v[i : i + 256] for k, v in x.items()}, "cpu"), mode
                )
                scores = torch.stack([net(**data).softmax(-1) for net in nets])
                chunks.append(scores.numpy())
            answers[mode] = np.concatenate(chunks, axis=1)
    np.savez(ROOT / f"scores_{name}_{prefix}.npz", **answers)
    print(name, prefix, flush=True)


def utility(p):
    return p[..., 0] - p[..., 1] - 10 * p[..., 2]


def pick(score, allowed):
    values = np.where(allowed, score, -np.inf)
    best = values.argmax(1)
    take = values[np.arange(len(values)), best]
    idx = np.where(np.isfinite(take), best, -1)
    return idx, take


def forward(name, prob, valid, g, *, persistence=0.9, uniform_links=False):
    # Дискретный фильтр с явной массой вне представленных состояний.
    # Переход на равномерную глобальную инициализацию сохраняет шанс после переноса.
    n = len(valid)
    out = np.zeros_like(prob)
    prior = np.zeros(valid.shape[1])
    starts = reset(name, n)
    for i in range(n):
        if starts[i]:
            prior[:] = 0
        ok = valid[i]
        if not ok.any():
            prior[:] = 0
            continue
        edge = g["past"][i].astype("f")
        link = g["temporal"][i] & ok[:, None]
        # Масштабы модели движения 1 м/с и 1 рад/с, шум совмещения 0,25 м и 0,15 рад.
        dt = edge[:, :, 7]
        cost = (np.expm1(edge[:, :, 0]) / 10) ** 2 / (0.25**2 + dt**2) + (
            np.expm1(edge[:, :, 1]) / 10
        ) ** 2 / (0.15**2 + dt**2)
        kernel = link.astype(float) if uniform_links else np.exp(-0.5 * cost) * link
        kernel /= np.maximum(1, kernel.sum(0))
        motion = kernel @ prior
        base = persistence * motion + (1 - persistence * motion.sum()) / ok.sum()
        post = prob[i].copy()
        post[:, 0] *= base * ok.sum()
        post /= post.sum(1, keepdims=True).clip(1e-10)
        out[i] = post
        prior = post[:, 0] * ok
        prior /= max(1, prior.sum())
    return out


def methods(name, prefix="both"):
    seq = np.load(ROOT / ("seq_" + name + ".npz"))
    h, valid = pack(seq["h"], seq["lengths"])
    g = dict(np.load(ROOT / ("graph_" + name + ".npz")))
    scores = dict(np.load(ROOT / f"scores_{name}_{prefix}.npz"))
    probs = {k: p.mean(0) for k, p in scores.items()}
    direct = valid & (h[:, :, 2] == 0)
    frame = direct & (h[:, :, 22] == 0)
    result = {}
    for title, mask, key in [
        ("count", frame, 8),
        ("corr", frame, 20),
        ("count_union", valid & (h[:, :, 22] == 0), 8),
    ]:
        result[title] = pick(h[:, :, key], mask)
    for title, mask, model in [
        ("frame", frame, "unary"),
        ("plain", direct, "unary"),
        ("fusion", valid & (h[:, :, 22] == 0), "unary"),
    ]:
        result[title] = pick(utility(probs[model]), mask)
    for mode, p in probs.items():
        result[mode] = pick(utility(p), valid)
    result["filter"] = pick(utility(forward(name, probs["unary"], direct, g)), direct)
    result["filter_union"] = pick(
        utility(forward(name, probs["unary"], valid, g)), valid
    )
    result["graph90"] = pick(probs["graph"][:, :, 0] - 0.9, valid)
    for i in range(3):
        result[f"seed{i}"] = pick(utility(scores["graph"][i]), valid)
    return result


if __name__ == "__main__":
    for s in sys.argv[2:]:
        predict(s, sys.argv[1])
