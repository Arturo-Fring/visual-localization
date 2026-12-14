"""Поиск окрестности EigenPlaces и взаимные RootSIFT-соответствия. Реализация для CUDA."""

import sys
import time

import numpy as np
import torch
from visual import ROOT, rows


def padded(d, n):
    x = np.zeros((n, 128), "f2")
    x[: min(len(d), n)] = d[:n]
    return x


class Retrieval:
    def __init__(self):
        a, b = zip(*[(v, padded(d, 400)) for v, _, d in rows("world")], strict=True)
        assert len(a) == 5700
        self.vec = torch.tensor(np.stack(a), device="cuda")
        self.desc = torch.tensor(np.stack(b), device="cuda")

    def match(self, vec, q, exclude=None, count=20):
        sim = vec @ self.vec.T
        if exclude is not None:
            sim.masked_fill_(
                torch.arange(len(self.vec), device="cuda")[None, :] // 6
                == exclude[:, None] // 6,
                -torch.inf,
            )
        values, views = sim.topk(count)
        refs = self.desc[views]
        # Строка — точка запроса, столбец — точка конкретной опорной камеры.
        corr = q[:, None] @ refs.transpose(-1, -2)
        best, j = corr.max(-1)
        back = corr.argmax(-2).gather(-1, j)
        corr.scatter_(-1, j.unsqueeze(-1), -1)
        second = corr.amax(-1)
        ratio = (
            (1 - best.float()).clamp_min(0) / (1 - second.float()).clamp_min(0.0001)
        ).sqrt()
        mutual = (
            (back == torch.arange(q.shape[1], device=q.device))
            & (best > 0)
            & (second < 1)
        )
        ratio.masked_fill_(~mutual, 2)
        v, i = ratio.topk(96, largest=False)
        return {
            "view": views.int(),
            "sim": values,
            "query": i.short(),
            "ref": j.gather(-1, i).short(),
            "ratio": v.half(),
            "cos": best.gather(-1, i),
        }


@torch.inference_mode()
def run(model, name, output=None):
    start = time.monotonic()
    q = list(rows(name))
    parts = []
    size = 8
    for i in range(0, len(q), size):
        group = q[i : i + size]
        vec = torch.tensor(np.stack([v for v, _, _ in group]), device="cuda")
        cap = 400 if name == "world" else 648
        desc = torch.tensor(
            np.stack([padded(d, cap) for _, _, d in group]), device="cuda"
        )
        ex = torch.arange(i, i + len(group), device="cuda") if name == "world" else None
        pred = model.match(vec, desc, ex)
        parts.append({k: v.cpu().numpy() for k, v in pred.items()})
    target = ROOT / "matches"
    target.mkdir(exist_ok=True)
    np.savez(
        target / ((output or name) + ".npz"),
        **{k: np.concatenate([b[k] for b in parts]) for k in parts[0]},
    )
    print(name, len(q), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = Retrieval()
    for name in sys.argv[1:]:
        n = (
            5700
            if name == "world"
            else 480
            if name.startswith("ood")
            else len(np.load(ROOT / name / "dt.npy"))
        )
        for _ in range(360):
            if (ROOT / "features" / name / f"{(n - 1) // 32:04}.npz").exists():
                break
            time.sleep(1)
        run(model, name)
