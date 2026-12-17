"""Pack a survey once, then localize from the package, RGB and K alone."""

import json
import resource
import sys
import time

import cv2
import numpy as np
from bank import load
from infer import Policy
from inputs import ROOT, Frames
from localize import dictionary, propagate, verify, vlad
from vision import extract


def pack(site, variant):
    begin = time.perf_counter()
    _, m, refs, _ = load(site, variant, "base")
    folder = ROOT / site / variant
    target = folder / "runtime"
    target.mkdir(exist_ok=True)
    offsets = np.cumsum([0] + [len(r[3]) for r in refs])
    code = dictionary(refs)
    index = np.stack([vlad(r[3], code) for r in refs])
    np.savez(
        target / "bank.npz",
        offsets=offsets,
        code=code,
        index=index,
        descriptors=np.vstack([r[3] for r in refs]).astype("e"),
        xyz=np.vstack([r[4] for r in refs]).astype("f"),
    )
    np.savez(
        target / "map.npz",
        poses=m["poses"],
        component=m.get("component", np.zeros(len(refs), int)),
    )
    links = json.loads((folder / "links.json").read_text())
    for e in links:
        del e["matches"]
    (target / "links.json").write_text(json.dumps(links))
    print(site, "pack", round(time.perf_counter() - begin, 3), flush=True)


class Runtime:
    period = 5

    def refresh(self, K):
        """Дополнительная проверка сопровождения для экспериментов с новыми точками."""

    def __init__(self, package, mode):
        self.mode = mode
        self.policy = Policy(package)
        with np.load(package / "bank.npz") as file:
            data = dict(file)
        self.index = data["index"]
        self.code = data["code"]
        self.refs = []
        for j, (a, b) in enumerate(zip(data["offsets"], data["offsets"][1:])):
            self.refs.append(
                (j, False, None, data["descriptors"][a:b].astype("f"), data["xyz"][a:b])
            )
        self.ids = [(r[0], False) for r in self.refs]
        self.reset()

    def reset(self):
        self.policy.last = None
        self.state = None
        self.age = 0

    def step(self, image, K):
        # No GT position, depth, time interval, distance or frame number.
        t = self.age
        self.age += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        previous = self.policy.last
        active = self.mode == "online" and t % self.period and previous is not None
        row = {"clip": 0, "h": [], "attempts": [], "global_search": False}
        if active and self.state:
            self.state = propagate(self.state, gray, self.refs, K)
            if self.state:
                self.refresh(K)
                h = self.state[1]
                row.update(h=[h], attempts=[h["ref"]])
                return row, self.policy.predict(row, self.ids)
        uv, desc = extract(image, "xfeat")
        desc = desc.astype("e").astype("f")
        if active:
            j = previous["j"]
            point = np.array(previous["T"])[:3, 3]
            near = self.policy.neighbors(j)
            candidates = sorted(
                near, key=lambda i: np.linalg.norm(near[i][:3, 3] - point)
            )[:3]
        else:
            candidates = []

        def check(indices, similarity=None):
            for rank, k in enumerate(indices):
                k = int(k)
                if k in row["attempts"]:
                    continue
                row["attempts"].append(k)
                h = verify(
                    self.refs[k],
                    uv,
                    desc,
                    K,
                    rank,
                    similarity[k] if similarity is not None else -1.0,
                )
                if h:
                    h["ref"] = k
                    row["h"].append(h)

        check(candidates)
        if not any(h["score"] >= 10 for h in row["h"]):
            row["global_search"] = True
            scores = self.index @ vlad(desc, self.code)
            check(np.argsort(-scores)[: 4 if self.mode == "four" else 8], scores)
        answers = self.policy.predict(row, self.ids)
        selected = answers.get("stream")
        self.state = None
        if selected:
            h = next(h for h in row["h"] if h["ref"] == selected["ref"])
            if h["score"] >= 10:
                self.state = (gray, h, uv)
        return row, answers


def benchmark(site, variant, mode):
    cv2.setRNGSeed(42)
    out = ROOT / site / variant
    package = out / "runtime"
    start = time.perf_counter()
    model = Runtime(package, mode)
    q = Frames(site, True)
    extract(q.rgb(q.queries()[0]), "xfeat")
    setup = time.perf_counter() - start
    rows = []
    for t, i in enumerate(q.queries()):
        if t % 30 == 0:
            model.reset()
        tick = time.perf_counter()
        row, answers = model.step(q.rgb(i), q.K)
        row.update(clip=t // 30, i=i, features=0.0, search=time.perf_counter() - tick)
        row["logged"] = answers.get("stream")
        rows.append(row)
    report = {
        "site": site,
        "variant": variant,
        "mode": mode,
        "bank_bytes": sum(f.stat().st_size for f in package.iterdir()),
        "setup": setup,
        "refs": model.ids,
        "rows": rows,
    }
    (out / (mode + ".json")).write_text(json.dumps(report, allow_nan=False))
    elapsed = np.array([r["search"] for r in rows]) * 1000
    stats = {
        "setup": setup,
        "n": len(rows),
        "median": float(np.median(elapsed)),
        "mean": float(np.mean(elapsed)),
        "p95": float(np.percentile(elapsed, 95)),
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "package_bytes": report["bank_bytes"],
        "global_searches": sum(r["global_search"] for r in rows),
        "flow": sum(any(h.get("flow", False) for h in r["h"]) for r in rows),
    }
    print(site, mode, stats, flush=True)
    (package.parent.parent / (variant + "-" + mode + "-timing.json")).write_text(
        json.dumps(stats)
    )


if __name__ == "__main__":
    tag, variant, mode = sys.argv[1].split("/")
    if mode == "pack":
        pack(tag, variant)
    else:
        benchmark(tag, variant, mode)
