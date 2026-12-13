"""Причинная локализация одной записи. Интерфейс принимает RGB и секунды."""

import json
import sys
import time

import cv2
import numpy as np
import torch
from appearance import CHECKPOINTS, HUB, SegformerForSemanticSegmentation, salad_model
from measure import MAPS, ROOT, Z, banks, encode, local

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
import geometry
from inference import decide, posterior
from pack import Links
from reliability import Risk, forest
from sequence_graph import Window


class Online:
    def __init__(self):
        geometry.init()
        self.maps = {s: m for s, m in zip(MAPS, geometry.scenes, strict=True)}
        self.banks = banks()
        weights = Z / "online.npz"
        if not weights.exists():
            weights = "docs/lab_evidence/dust2-lattice/online.npz"
        self.model = dict(np.load(weights))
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
            [np.load(ROOT / "topology" / s / "ref_salad.npy") for s in MAPS]
        )
        self.reset()

    def reset(self):
        self.window = Window(self.maps)
        self.links = Links(self.maps)
        self.risk = Risk("soft")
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
        row = self.window.extend(
            gray, geometry.infer(features), features["p"], hist, sim
        )
        x, m = self.links.step(row["h"], dt)
        x = x.astype("f")
        w, null = posterior(x[None], m[None], "flow", self.model["flow"])
        j, p = decide(m[None], w)
        i = int(j[0])
        score = self.risk.step(x, m, w[0], i, dt)
        conf = forest(self.model, score) if m[i, 0] and m[i, 9] >= 0 else 0.0
        accepted = conf >= 0.8
        return {
            "timestamp": timestamp,
            "status": "localized"
            if accepted
            else "no_pose"
            if not m[i, 0]
            else "outside_mask"
            if m[i, 9] < 0
            else "uncertain",
            "map_mass": {
                s: float(w[0, m[:, 1] == site].sum()) for site, s in enumerate(MAPS)
            },
            "map": MAPS[int(m[i, 1])] if accepted else None,
            "place": int(m[i, 4]) if accepted else None,
            "xy": m[i, 2:4].tolist() if accepted else None,
            "confidence": conf,
            "raw_mass": float(p[0]),
            "null": float(null[0]),
            "candidates": len(row["h"]),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    system = Online()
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
