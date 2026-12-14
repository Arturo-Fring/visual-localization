"""Общий классификатор риска и граф сообщений по локальным системам координат."""

import sys
import time

import numpy as np
import torch
from relations import pack, reset, unary
from torch import nn
from visual import ROOT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def inputs(name):
    seq = dict(np.load(ROOT / ("seq_" + name + ".npz")))
    h, mask = pack(seq["h"], seq["lengths"])
    g = dict(np.load(ROOT / ("graph_" + name + ".npz")))
    x = unary(h)
    prev = np.roll(x, 1, axis=0)
    prev[reset(name, len(h))] = 0
    return {
        "x": x,
        "prev": prev,
        "mask": mask,
        "current": g["current"].astype("f"),
        "past": g["past"].astype("f"),
        "linked": g["linked"] & mask[:, None, :],
        "temporal": g["temporal"] & np.roll(mask, 1, axis=0)[:, None, :],
    }


def tensors(data, dev=DEVICE):
    return {k: torch.as_tensor(v, device=dev) for k, v in data.items()}


class Messages(nn.Module):
    """Агрегирование по соседям с обучаемым пропусканием сообщений и счётчиком."""

    def __init__(self, width=24):
        super().__init__()
        self.send = nn.Linear(width, width, bias=False)
        self.receive = nn.Linear(width, width, bias=False)
        self.pair = nn.Linear(8, width)
        self.out = nn.Linear(width, 13)

    def forward(self, x, y, pair, active):
        a = self.send(y)[:, None] + self.receive(x)[:, :, None] + self.pair(pair)
        raw = self.out(torch.nn.functional.silu(a))
        weight = torch.sigmoid(raw[:, :, :, -1:]) * active.unsqueeze(-1)
        mass = weight.sum(2)
        return torch.cat(
            [(raw[:, :, :, :-1] * weight).sum(2) / (1 + mass), torch.log1p(mass)],
            dim=-1,
        )


class Network(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("mean", torch.zeros(21))
        self.register_buffer("std", torch.ones(21))
        self.encode = nn.Sequential(
            nn.Linear(21, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.intra = Messages()
        self.history = Messages()
        self.predict = nn.Sequential(nn.Linear(50, 32), nn.SiLU(), nn.Linear(32, 3))

    def embed(self, x):
        z = ((x - self.mean) / self.std).clamp(-5, 5)
        if self.mode == "geometry":
            z = z.clone()
            z[..., 18:] = 0
        return self.encode(z)

    def forward(self, x, prev, mask, current, past, linked, temporal):
        z = self.embed(x)
        zero = torch.zeros_like(z[:, :, :13])
        m = (
            self.intra(z, z, current, linked)
            if self.mode in ("space", "graph", "blind")
            else zero
        )
        h = (
            self.history(z, self.embed(prev), past, temporal)
            if self.mode in ("time", "graph", "blind")
            else zero
        )
        return self.predict(torch.cat([z, m, h], dim=-1))


def subset(data, mode):
    if mode == "blind":
        # Контроль внимания без геометрии, с теми же размерами и соседями.
        data = dict(
            data,
            current=torch.zeros_like(data["current"]),
            past=torch.zeros_like(data["past"]),
        )
    return data


def train(names, modes, seed):
    # Только размеченные кадры обучающих маршрутов.
    sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
    from assess_relay import Audit

    cases = []
    for name in names:
        assert name in ("train", "aug")
        seq = np.load(ROOT / ("seq_" + name + ".npz"))
        err = Audit(name, seq["h"], seq["lengths"]).err
        x = inputs(name)
        y = np.zeros_like(x["mask"], int)
        y[x["mask"]] = np.select([err <= 0.5, err <= 2], [0, 1], default=2)
        cases.append((x, y))
    data = tensors({k: np.concatenate([x[k] for x, _ in cases]) for k in cases[0][0]})
    y = torch.tensor(np.concatenate([t for _, t in cases]), device=DEVICE)
    values = data["x"][data["mask"]]
    for mode in modes:
        torch.manual_seed(seed)
        model = Network(mode).to(DEVICE)
        model.mean.copy_(values.mean(0))
        model.std.copy_(values.std(0).clamp_min(0.01))
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        start = time.monotonic()
        d = subset(data, mode)
        for epoch in range(10):
            for ix in torch.randperm(len(y), device=DEVICE).split(128):
                batch = {k: v[ix] for k, v in d.items()}
                out = model(**batch)
                loss = nn.functional.cross_entropy(
                    out[batch["mask"]], y[ix][batch["mask"]]
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        prefix = "both" if len(names) > 1 else "clean"
        torch.save(model.cpu().state_dict(), ROOT / f"{prefix}_{mode}_{seed}.pt")
        print(
            prefix,
            mode,
            seed,
            round(loss.item(), 4),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for seed in [410, 411, 412]:
        train(
            sys.argv[1:], ("geometry", "unary", "blind", "space", "time", "graph"), seed
        )
