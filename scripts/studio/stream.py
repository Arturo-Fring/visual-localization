"""Последовательный RGB-проход на замороженных компонентах ROOM. Без чтения эталона."""

import gzip
import hashlib
import json
import sys
import time

import cv2
import numpy as np
import torch

sys.path.append(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
from catalog import BASE, paths
from decision import answer, features, rank
from features import local
from measure import Bank
from observations import Room, Window
from room_data import ROOT, SITES, bundle


def run(name):
    _, out, mode, site = paths(name)
    out.mkdir(exist_ok=True, parents=True)
    data = BASE / "drives" / site
    files = sorted((data / "rgb").glob("?????.png"))
    dt = np.load(data / "dt.npy")
    if len(files) != len(dt):
        raise ValueError("Проезд не записан")
    maps = {
        s: Room(mode, s, False)
        for s in (SITES if mode in ("sensor", "stereo") else (site,))
    }
    models = {s: Bank(bundle(mode, s) / "bank.npz") for s in maps}
    frozen = dict(np.load(ROOT / "weights.npz"))
    window = Window(maps)
    history = []
    previous = []
    sim = np.zeros(sum(len(m.refs) for m in maps.values()))
    start = time.monotonic()
    with gzip.open(out / "pending.gz", "wt", compresslevel=2) as log:
        for i, file in enumerate(files):
            assert int(file.stem) == i and dt[i] > 0
            raw = file.read_bytes()
            rgb = cv2.imdecode(np.frombuffer(raw, "u1"), 1)[:, :, ::-1].copy()
            now = time.monotonic()
            p, d = local(rgb)
            direct = []
            for s, m in maps.items():
                direct.extend(m.propose(p, *models[s].match(d)))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rows = window.extend(gray, direct, p, np.zeros(1), sim)["h"]
            history = [float(dt[i])] + history[:2]
            x = features(rows, previous, dt[i], history)
            scores = rank(rows, x, frozen, "plain")
            result = answer(rows, scores)
            previous = rows
            ms = 1000 * (time.monotonic() - now)
            # У каждого решения отдельная поддержка 2D–3D, включая переносы LK.
            for j, h in enumerate(rows):
                h["score"] = float(scores[j])
                h["uv"] = np.round(h["uv"], 3).tolist()
            entry = {
                "i": i,
                "dt": history[0],
                "ms": ms,
                "hash": hashlib.sha256(raw).hexdigest(),
                "pose": result,
                "h": rows,
            }
            print(json.dumps(entry, separators=(",", ":"), allow_nan=False), file=log)
            if i % 300 == 299:
                print(name, i + 1, round(time.monotonic() - start, 1), flush=True)
    (out / "pending.gz").replace(out / "stream.jsonl.gz")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(sys.argv[1])
