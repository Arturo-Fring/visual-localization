"""Инициализация из локальных весов по тензору без второй копии в RAM."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def local_model(cls, folder, *args, **kwargs):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    if "encoder_config" in cfg:
        cfg["encoder_config"]["torch_hub_pretrained"] = False
    with torch.device("cuda"):
        net = cls(**cfg)
    dst = net.state_dict()
    with (
        safe_open(folder / "model.safetensors", framework="pt", device="cpu") as src,
        torch.no_grad(),
    ):
        assert not set(src.keys()) - set(dst)
        names = list(src.keys())
        stored = {(dst[k].data_ptr(), dst[k].shape, dst[k].stride()) for k in names}
        missing = {
            k
            for k, t in dst.items()
            if (t.data_ptr(), t.shape, t.stride()) not in stored
        }
        assert not missing, sorted(missing)[:10]
        for k in names:
            dst[k].copy_(src.get_tensor(k))
    return net
