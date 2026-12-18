"""Пассивная локализация на одном потоке RGB. Нет зависимости от папки eval."""

import json
import sys
import time

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
import itertools

import cv2
import numpy as np
import torch
from consensus import nearest, refine
from decide import utility
from encode import model
from features import local
from learn import Network, tensors
from pairs import Retrieval, padded
from PIL import Image
from relations import PAD, Geometry, unary
from solve import COLUMNS, Mapper
from track import Tracker
from visual import ROOT


class Localizer:
    def __init__(
        self,
        map_key="world",
        decoder=None,
        transport=True,
        *,
        device="cuda",
        cached=False,
    ):
        if decoder is None:
            decoder = "closure" if map_key == "world" else "base"
        if not cached:
            self.model = model(save=False, device=device)
        self.key = map_key
        if map_key == "world":
            self.mapper = Mapper()
            self.index = Retrieval()
        elif map_key in ("rooms", "court"):
            from bridge import RoomMapper
            from room_data import bundle
            from scipy.spatial import cKDTree

            self.mapper = RoomMapper(map_key)
            self.site = np.load(ROOT / f"room_{map_key}.npz")["site"]
            self.maps = ["office", "apartment_0"] if map_key == "rooms" else ["court"]
            self.lookup = {}
            for s in self.maps:
                p = bundle("dust" if s == "court" else "stereo", s)
                grid = np.load(p / "auto.npz")
                lab = np.load(p / "places.npz")["labels"]
                cells = np.argwhere(lab >= 0)
                self.lookup[s] = (
                    cKDTree(grid["origin"] + cells * 0.05),
                    lab[tuple(cells.T)],
                )
            if not cached:
                r = Retrieval.__new__(Retrieval)
                r.vec = torch.as_tensor(
                    np.load(ROOT / f"room_{map_key}_vec.npy"), device=device
                )
                d = np.load(ROOT / f"room_{map_key}_desc.npy", mmap_mode="r")
                o = self.mapper.off
                r.desc = torch.empty(
                    (len(o) - 1, 400, 128), dtype=torch.float16, device=device
                )
                for i, (l, j) in enumerate(itertools.pairwise(o)):
                    r.desc[i] = torch.from_numpy(padded(d[l:j], 400))
                self.index = r
        else:
            raise ValueError(map_key)
        self.geo = Geometry(self.mapper.graph)
        self.address_graph = self.mapper.graph
        if decoder != "base":
            from atlas_links import atlas

            if map_key != "world":
                raise ValueError("У ROOM своя топология")
            self.address_graph = atlas(decoder)
        self.configure(transport)

    def configure(self, transport=True, surface=None):
        """Общий декодер для живого RGB и ранее сохранённых соответствий."""
        self.nets = []
        for seed in (410, 411, 412):
            net = Network("time")
            net.load_state_dict(
                torch.load(
                    ROOT / f"both_time_{seed}.pt", map_location="cpu", weights_only=True
                )
            )
            self.nets.append(net.eval())
        self.transport = None
        if transport:
            from transport import Surface, Transport

            surface = surface or Surface(
                self.address_graph, None if self.key == "world" else self.mapper
            )
            self.transport = Transport(surface, self.mapper.graph, mode="fresh")
        self.reset()

    def reset(self):
        if self.transport is not None:
            self.transport.reset()
        self.tracker = Tracker(self.mapper)
        self.prev = np.zeros((1, PAD, len(COLUMNS)), "f")
        self.size = 0

    @torch.inference_mode()
    def step(self, rgb, dt):
        if (
            rgb.shape != (360, 480, 3)
            or rgb.dtype != np.uint8
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("Ожидается RGB uint8 480×360 и dt в секундах")
        device = self.index.vec.device
        tensor = self.model.transform(Image.fromarray(rgb))[None].to(device)
        vec = self.model.model.aggregation(self.model.model.backbone(tensor))
        p, d = local(rgb)
        desc = torch.tensor(padded(d, 648)[None], device=device)
        m = {k: v[0].cpu().numpy() for k, v in self.index.match(vec, desc).items()}
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return self.observe(gray, p, m, dt)

    @torch.inference_mode()
    def observe(self, gray, p, m, dt):
        h, branches = self.tracker.step(gray, p, m, dt)
        n = len(h)
        # Только предыдущий набор поз и текущее наблюдение.
        item = np.zeros_like(self.prev)
        item[0, :n] = h
        pair, links = self.geo.edges(item, self.prev, np.array([dt]))
        x = unary(item)
        data = tensors(
            {
                "x": x,
                "prev": unary(self.prev),
                "mask": np.arange(PAD)[None] < n,
                "current": pair,
                "past": pair.astype("f2").astype("f"),
                "linked": links,
                "temporal": links & (np.arange(PAD) < self.size),
            },
            dev="cpu",
        )
        self.prev, self.size = item, n
        prob = (
            torch.stack([net(**data).softmax(-1) for net in self.nets])
            .mean(0)[0, :n]
            .numpy()
        )
        values = utility(prob)
        self.trace = {"branches": branches, "prob": prob, "score": values}
        if self.transport is None:
            if not n or values.max() < 0:
                return None
            j = int(values.argmax())
            leader = h[j]
            center, votes = refine(self.mapper.graph, h, values, j)
            reason = 1
        else:
            leader = self.transport.step(h, values, dt, gray=gray)
            self.trace["flow"] = self.transport.proposal
            if leader is None:
                return None
            j = self.transport.index
            reason = self.transport.reason
            center = leader[3:6]
            # Новая ветвь не проходила через сеть оценки исходных кандидатов.
            votes = (
                refine(self.mapper.graph, h, values, j)[1]
                if j >= 0
                else int(leader[17])
            )
        self.trace["winner"] = j if j >= 0 else None
        self.trace["rotation"] = (
            branches[j][1][2] if j >= 0 else self.transport.proposal.rotation
        )
        station = int(leader[0])
        if self.key == "world":
            address = nearest(self.address_graph, station, center)
            site = self.key
            pos = center
        else:
            pos = center + self.mapper.centers[station]
            site = self.maps[self.site[station]]
            tree, labels = self.lookup[site]
            gap, i = tree.query(pos[:2])
            address = int(labels[i]) if gap <= 0.426 else None
        return {
            "map": site,
            "place": address,
            "station": station,
            "xyz": pos.tolist(),
            "yaw": float(leader[6]),
            "support": votes,
            "confidence": float(prob[j, 0]) if j >= 0 else None,
            "source": {1: "registration", 2: "alternative", 3: "transport"}[reason],
            "inliers": int(leader[8]),
        }


def replay(key, folder, limit, decoder):
    from pathlib import Path

    p = Path(folder)
    dt = np.load(p / "dt.npy")
    source = p / "rgb" if (p / "rgb").is_dir() else p
    loc = Localizer(
        key, None if decoder == "legacy" else decoder, transport=decoder != "legacy"
    )
    for i, interval in enumerate(dt[:limit]):
        rgb = cv2.cvtColor(cv2.imread(str(source / f"{i:05}.png")), cv2.COLOR_BGR2RGB)
        start = time.monotonic()
        result = loc.step(rgb, interval)
        print(
            json.dumps(
                {"frame": i, "answer": result, "ms": 1000 * (time.monotonic() - start)},
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    replay(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        sys.argv[4] if len(sys.argv) > 4 else None,
    )
