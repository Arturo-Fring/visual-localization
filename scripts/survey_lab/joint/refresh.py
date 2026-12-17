"""Пополняет сопровождение новыми измерениями из локальной карты только по RGB."""

import json
import resource
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from decisions import compact
from deploy import Runtime
from independent import stream
from localize import fit_pairs
from measure import actual, error, quant
from sensors import B, Sensor, folder, write
from vision import angle, extract, features, move


class Renew(Runtime):
    def __init__(self, site, interval, fresh):
        super().__init__(folder(site) / "runtime", "online")
        self.period = interval
        self.fresh = fresh
        self.added = 0
        self.source = Sensor(site)
        self.frames = np.load(folder(site) / "map.npz")["ids"]

        self.photo = lru_cache(4)(self.photo)

    def photo(self, j):
        return cv2.cvtColor(self.source.rgb(self.frames[j]), cv2.COLOR_BGR2GRAY)

    def refresh(self, K):
        if not self.fresh or self.state is None:
            return
        gray, h, p = self.state
        j = h["j"]
        r = self.refs[j]
        x = r[4]
        a, b = np.array(h["matches"]).T
        uv = x @ self.source.K.T
        uv = uv[:, :2] / uv[:, 2:].clip(0.01)
        q = move(x, np.linalg.inv(h["T"])) @ K.T
        y = q[:, :2] / q[:, 2:].clip(0.01)
        use = (q[:, 2] > 0.25) & (y > 8).all(1) & (y < [472, 352]).all(1)
        use[a] = False
        idx = np.flatnonzero(use)[:120]
        if len(idx) < 6:
            return
        src = self.photo(j)
        flow = cv2.calcOpticalFlowPyrLK
        u = np.ascontiguousarray(uv[idx], dtype="f")
        v, ok, err = flow(
            src,
            gray,
            u,
            y[idx].astype("f"),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            maxLevel=1,
        )
        w, back, _ = flow(gray, src, v, None, maxLevel=1)
        good = (
            (ok[:, 0] > 0)
            & (back[:, 0] > 0)
            & (err[:, 0] < 16)
            & (np.linalg.norm(w - u, axis=1) < 1)
            & (np.linalg.norm(y[idx] - v, axis=1) < 5)
        )
        if sum(good) < 4:
            return
        z = np.vstack([p[b], v[good]])
        result = fit_pairs(r, z, np.r_[a, idx[good]], np.arange(len(z)), K, 0, -2.0)
        if not result or result["n"] <= len(a) or result["score"] < 12:
            return
        D = np.linalg.inv(h["T"]) @ result["T"]
        if angle(D) > 4 or np.linalg.norm(D[:3, 3]) > 0.1:
            return
        result.update(ref=j, flow=True)
        self.added += int(sum(idx >= len(a) for _, idx in result["matches"]))
        self.state = gray, result, z


def playback(mode):
    # Контрольный поток Chess 05 с вставками TUM без сигнала смены помещения.
    site = "chess"
    cadence = int(mode.split("-")[0])
    fresh = mode.endswith("fresh")
    model = Renew(site, cadence, fresh)
    cv2.setRNGSeed(42)
    extract(np.zeros((360, 480, 3), "u1"), "xfeat")
    data = []
    for f, i in stream():
        img = f.rgb(i)
        tick = time.perf_counter()
        row, a = model.step(img, f.K)
        ms = (time.perf_counter() - tick) * 1000
        data.append((f, i, compact(a.get("stream")), row["global_search"], ms))
    survey = actual(model.source, model.frames)
    success = []
    n = 0
    bad = 0
    foreign = 0
    missing = 0
    for f, i, d, _, _ in data:
        if f.site != site:
            foreign += int(bool(d))
            continue
        n += 1
        if d:
            e, a = error(np.linalg.inv(actual(f, [i])[0]) @ survey[d["j"]] @ d["T"])
            bad += int(e > 2 or a > 60)
            success.append(e <= 0.5 and a <= 20)
        else:
            missing += 1
            success.append(False)
    delays = [
        next((k for k in range(20) if success[j + k]), 20) for j in range(20, n, 20)
    ]
    ms = np.array([r[-1] for r in data])
    record = {
        "known": n,
        "ok": sum(success),
        "gross": bad,
        "refused": missing,
        "foreign": foreign,
        "unknown": len(data) - n,
        "delay": delays,
        "new": model.added,
        "search": sum(bool(x[-2]) for x in data),
        "ms": quant(ms),
        "mean_ms": ms.mean(),
        "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "package_mb": sum(
            p.stat().st_size for p in (folder(site) / "runtime").glob("*")
        )
        / 1e6,
    }
    write("runtime-" + mode, record)
    print(mode, record, flush=True)


def wrong():
    # Навязываем фактического конкурента из журнала Office только в первом кадре.
    q = Sensor("office", True)
    base = json.loads((B / "office-decisions.json").read_text())
    t = actual(Sensor("office"), base["ids"])
    out = {}
    for period, fresh in [(1, False), (5, False), (5, True), (12, True)]:
        model = Renew("office", period, fresh)
        cases = []
        for start in [123, 143]:
            model.reset()
            row = base["rows"][start]
            decision = row["choices"]["pnp"]
            h = next(h for h in row["h"] if h["j"] == decision["j"])
            gray = cv2.cvtColor(q.rgb(row["i"]), cv2.COLOR_BGR2GRAY)
            model.state = gray, h, features(q, row["i"], "xfeat")[0]
            model.policy.last = decision
            model.policy.clip = 0
            model.age = 1
            answers = ["wrong"]
            for r in base["rows"][start + 1 : (start // 30 + 1) * 30]:
                _, d = model.step(q.rgb(r["i"]), q.K)
                a = d.get("stream")
                if not a:
                    answers.append("skip")
                    continue
                dist, rot = error(
                    np.linalg.inv(actual(q, [r["i"]])[0]) @ t[a["j"]] @ a["T"]
                )
                answers.append(
                    "ok"
                    if dist <= 0.5 and rot <= 20
                    else "wrong"
                    if dist > 2 or rot > 60
                    else "other"
                )
            cases.append(" ".join(answers))
        out[str(period) + str(fresh)] = cases
    write("forced", out)
    print(out)


if __name__ == "__main__":
    if sys.argv[1] == "forced":
        wrong()
    else:
        playback(sys.argv[1])
