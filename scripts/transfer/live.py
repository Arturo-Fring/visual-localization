"""Интерфейс с естественным потоком RGB. Состояние сбрасывается только по команде."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from appearance import CHECKPOINTS, HUB, SegformerForSemanticSegmentation, salad_model
from measure import ROOT, encode, local

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from geometry import Scene
from matching import banks as paths
from measure import Bank
from reliability import forest
from replay import FROZEN, Tracker
from workspace import KNOWN
from workspace import ROOT as CACHE


class Online:
    def __init__(self, version="finite", mode="guard"):
        if version not in ("metric", "finite") or mode not in (
            "guard",
            "graph",
            "temporal",
        ):
            raise ValueError(
                "Ожидается карта finite или metric и режим guard, graph или temporal"
            )
        self.mode = mode
        base = CACHE / version
        self.maps = {s: Scene(s, root=base) for s in KNOWN}
        self.banks = [Bank(p) for s in KNOWN for p in paths(base, s, ["rotate"])]
        self.model = dict(np.load(FROZEN))
        weights = CACHE / "metric"
        name = "temporal.npz" if mode == "temporal" else "graph.npz"
        if not (weights / name).is_file() or not (weights / "limit.npy").is_file():
            weights = Path("docs/lab_evidence/transfer")
        self.quality = dict(np.load(weights / name))
        self.limit = float(np.load(weights / "limit.npy"))
        self.sem = (
            SegformerForSemanticSegmentation.from_pretrained(
                ROOT / "field/segformer", local_files_only=True
            )
            .cuda()
            .eval()
        )
        self.salad = (
            salad_model(HUB / "serizba_salad_main", CHECKPOINTS / "dino_salad.ckpt")
            .cuda()
            .eval()
        )
        self.ref = np.vstack(
            [np.load(base / "topology" / s / "ref_salad.npy") for s in KNOWN]
        )
        self.reset()

    def reset(self):
        self.system = Tracker(self.maps, self.model)
        self.clock = None

    @torch.inference_mode()
    def observe(self, rgb, timestamp, gray=None):
        if rgb.shape != (360, 480, 3):
            raise ValueError("Ожидается RGB Atlas 480×360")
        dt = 0.2 if self.clock is None else timestamp - self.clock
        if dt <= 0 or not np.isfinite(timestamp):
            raise ValueError("Нужно монотонное время в секундах")
        self.clock = timestamp
        if gray is None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        def prep(size, kind):
            a = (
                torch.from_numpy(cv2.resize(rgb, size, interpolation=kind))
                .cuda()
                .float()
                / 255
            )
            return (
                (a - a.new_tensor([0.485, 0.456, 0.406]))
                / a.new_tensor([0.229, 0.224, 0.225])
            ).permute(2, 0, 1)[None]

        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.sem(pixel_values=prep((512, 512), cv2.INTER_LINEAR)).logits
        hist = logits.float().softmax(1).mean((2, 3)).cpu().numpy()[0]
        sim = self.ref @ self.salad(prep((336, 252), cv2.INTER_AREA)).cpu().numpy()[0]
        features = encode(self.banks, *local(rgb))
        row, nodes = self.system.step(gray, dt, features, hist, sim)
        m, x = row["m"], row["x"]
        keep = (m[:, 0] > 0) & (m[:, 9] >= 0)
        scores = np.zeros(len(m))
        for i in np.flatnonzero(keep):
            scores[i] = forest(self.quality, x[i])
        supported = (x[:, 18] >= sim.max() - 1.0e-6) & (x[:, 18] >= self.limit)
        quality = scores * supported if self.mode == "guard" else scores
        j = quality.argmax()
        accepted = quality[j] >= 0.8
        return {
            "timestamp": timestamp,
            "status": "localized"
            if accepted
            else "no_pose"
            if not nodes
            else "outside_mask"
            if not keep.any()
            else "visual_conflict"
            if scores.max() >= 0.8
            else "uncertain",
            "map": KNOWN[int(m[j, 1])] if accepted else None,
            "place": int(m[j, 4]) if accepted else None,
            "xy": m[j, 2:4].tolist() if accepted else None,
            "confidence": float(quality[j]),
            "before_guard": float(scores.max()),
            "candidates": len(nodes),
            "frozen": float(row["confidence"]),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    system = Online(*sys.argv[1:])
    for line in sys.stdin:
        item = json.loads(line)
        if item.get("reset"):
            system.reset()
        t = time.perf_counter()
        im = cv2.imread(item["rgb"])
        if im is None:
            raise FileNotFoundError(item["rgb"])
        row = system.observe(
            cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
            item["timestamp"],
            cv2.imread(item["rgb"], cv2.IMREAD_GRAYSCALE),
        )
        row["ms"] = 1000 * (time.perf_counter() - t)
        print(json.dumps(row), flush=True)
