"""Relay Fresh на 2 Гц. Повторяем всю историю после прореживания RGB."""

import cv2
import numpy as np
import track
from bridge import RoomMapper
from decide import predict
from optical import correspond
from propose import image_file
from relations import build
from transport_run import run, scenario
from visual import ROOT, read


def replay():
    cv2.setNumThreads(1)
    name = "room-office"
    tag = name + "-2hz"
    track.mapper = RoomMapper("rooms")
    track.split = name
    track.matches = dict(np.load(ROOT / "matches" / (name + ".npz")))
    track.features = read(name, ["p", "counts"])
    track.off = np.r_[0, np.cumsum(track.features["counts"])]
    dt = np.load(ROOT.parent / "studio/drives/office/dt.npy")
    assert len(dt) == 1800 and np.allclose(dt, 0.125)
    track.dt = 4 * dt
    h, ms = zip(*track.clip((0, 1800, 4)), strict=True)
    lengths = np.array(list(map(len, h)))
    seq = {"h": np.vstack(h), "lengths": lengths, "dt": track.dt[::4], "ms": ms}
    np.savez(ROOT / f"seq_{tag}.npz", **seq)
    build(tag, track.mapper.graph)
    predict(tag, "both")

    def fetch(k):
        return cv2.imread(str(image_file(name, k * 4)), 0)

    last = None
    pairs = []
    for i in range(len(h)):
        current = fetch(i)
        pairs.append(correspond(last, current))
        last = current
    edges = {
        "edges": np.vstack(pairs),
        "off": np.r_[0, np.cumsum(list(map(len, pairs)))],
    }
    run(tag, scenario(name), (seq, edges), variant="fresh", source=fetch, mode="fresh")


if __name__ == "__main__":
    replay()
