"""Два проезда коридора. Загрузчик не читает ни траектории, ни одометрию."""

import json
from pathlib import Path

import cv2
import numpy as np
from chain import estimate
from decisions import choose
from inputs import Frames
from passive import Observations, Passive, compact, patch, rank, select
from rigid import image
from sensors import B, reference
from sequence import WEIGHTS, fingerprint
from vision import features

OUT = B / "corridor.json"


def nearest(t, clock):
    return abs(t[:, None] - clock).argmin(1)


class Corridor(Frames):
    site = "corridor"
    stream = None

    def __init__(self, query=False, session=4):
        self.query = query
        if query and session != 4:
            self.stream = f"query{session}"
        self.base = Path(".lab/loris") / (
            f"corridor1-{session}" if query else "corridor1-3"
        )
        rgb = np.loadtxt(self.base / "color.txt", dtype=str)[:: 15 if query else 10]
        self.files = [self.base / p for p in rgb[:, 1]]
        self.t = rgb[:, 0].astype(float)
        assert np.all(np.diff(self.t) > 0)
        config = cv2.FileStorage(str(self.base / "sensors.yaml"), cv2.FILE_STORAGE_READ)
        info = config.getNode("d400_color_optical_frame")
        fx, cx, fy, cy = info.getNode("intrinsics").mat().ravel()
        assert not np.any(info.getNode("distortion_coefficients").mat())
        self.K = np.array([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1.0]])
        self.K[:2] *= np.array([[480 / 848], [360 / 480]])
        self.K[:2, 2] -= 0.5
        if not query:
            z = np.loadtxt(self.base / "aligned_depth.txt", dtype=str)
            ids = nearest(self.t, z[:, 0].astype(float))
            self.z = [self.base / p for p in z[ids, 1]]
            self.lag = abs(self.t - z[ids, 0].astype(float))

    def depth(self, i):
        if self.query:
            raise PermissionError("Только RGB")
        v = cv2.imread(str(self.z[i]), -1)
        assert v.dtype == np.uint16 and v.shape == (480, 848)
        return (
            cv2.resize(v, (480, 360), interpolation=cv2.INTER_NEAREST_EXACT).astype("f")
            * 0.001
        )


def predict(session=4):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    f, q = Corridor(), Corridor(True, session)
    dest = OUT if session == 4 else B / f"corridor{session}.json"
    w = json.loads(WEIGHTS.read_text())["all"]
    refs, templates, hashes = [], [], []
    P = np.tile(np.eye(4), (len(f.files), 1, 1))
    C = np.arange(len(P))
    last = None
    for j in range(len(P)):
        x, d, p = reference(f, j)
        im = f.rgb(j)
        hashes.append(fingerprint(im))
        refs.append((j, False, p, d, x))
        templates.append(patch(im, f.depth(j), f.K))
        current = ((x, d, p), image(f, j))
        if last is not None:
            e = estimate(last[0], current[0], last[1], current[1], f.K)
            if e["ok"]:
                P[j] = P[j - 1] @ e["T"]
                C[j] = C[j - 1]
        last = current
    obs = Observations(q.K, refs, templates, P, C)
    modes = {
        "fresh": Passive(obs, w),
        "renew": Passive(obs, w, renew=True),
        "fallback": Passive(obs, w, renew="fallback"),
    }
    rows = []
    dt = np.diff(q.t, prepend=q.t[0] - 0.5)
    for i, step in enumerate(dt):
        im = q.rgb(i)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        p, d, _ = features(q, i, "xfeat")
        top, hs = obs.search(gray, (p, d))
        order = rank(hs, w)
        answers = {"pnp": compact(choose(hs)), "single": compact(select(obs, order)[0])}
        for key, run in modes.items():
            h, _ = run.decide(gray, p, order, step)
            answers[key] = compact(h)
        rows.append(
            {
                "i": i,
                "sha": fingerprint(im),
                "top": top,
                "answers": answers,
                "h": [{k: v for k, v in h.items() if k != "matches"} for h in hs],
            }
        )
    dest.write_text(
        json.dumps(
            {"P": P, "components": C, "hashes": hashes, "rows": rows, "dt": dt},
            allow_nan=False,
            default=lambda v: v.tolist(),
        )
    )
    print(dest, len(P), len(set(C)), len(rows))


def corroborate():
    """Второй дескриптор для тех же восьми видов. Ответы храним отдельно."""
    from paired import attempt
    from passive import Geometry
    from vision import lift

    cv2.setNumThreads(1)
    f = Corridor()
    refs = []
    for i in range(len(f.files)):
        p, d, _ = features(f, i, "sift")
        x = lift(p, f.depth(i), f.K)
        use = (x[:, 2] > 0.25) & (x[:, 2] < 10)
        refs.append((i, False, p[use], d[use], x[use]))
    for session in [4, 2]:
        src = OUT if session == 4 else B / "corridor2.json"
        data = json.loads(src.read_text())
        q = Corridor(True, session)
        graph = Geometry(np.array(data["P"]), data["components"])
        out = []
        for r in data["rows"]:
            p, d, _ = features(q, r["i"], "sift")
            roots = [attempt(refs[j], p, d, q.K, "sift")["h"] for j in r["top"]]
            roots = {h["j"]: h for h in roots if h}
            root = choose(roots.values())
            joint = [
                h for h in r["h"] if h["j"] in roots and graph.close(h, roots[h["j"]])
            ]
            agreed = choose(joint)
            # У одного вида совпали 3D-решения двух описателей. Порог PnP проверяем у XFeat.
            out.append(
                {
                    "root": compact(root),
                    "agreed": compact(agreed),
                    "either": compact(choose([*r["h"], *roots.values()])),
                    "both": compact(
                        choose([h for h in joint if choose([roots[h["j"]]])])
                    ),
                }
            )
        (B / (src.stem + "-root.json")).write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    import sys

    if "root" in sys.argv:
        corroborate()
    else:
        predict(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
