"""Данные и запись парных ответов. Модуль не импортирует оценщик."""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from acquire import O, hints
from catalog import BASE, paths
from decisions import choose
from passive import Observations, Passive, compact, patch, rank, select
from sensors import B, Sensor, bank
from vision import features

OUT = B / "181201"
WEIGHTS = Path(__file__).with_name("passive.json")


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT / (name + ".json")).write_text(
        json.dumps(value, default=lambda x: x.tolist(), allow_nan=False)
    )


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def stream(name):
    if name.startswith("stairs"):
        s = Sensor(name, name in ("stairs01", "stairs04"))
        assert len(s.files) == 500
        return s
    if name.startswith("global"):
        return Sensor("global_dust", name != "global_ref")
    if name in ("office", "office2"):
        return Sensor(name, True)
    s = Sensor("office", True)
    s.base = {"studio": BASE, "new": OUT, "hold": O}[name] / "drives/office"
    s.stream = {"studio": "audit_studio", "new": "181201", "hold": "query"}[name]
    if name == "hold":
        s.site = "audit_rgb"
    s.files = sorted((s.base / "rgb").glob("*.png"))
    assert len(s.files) == (1800 if name == "studio" else 450)
    return s


def fingerprint(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def office_poses():
    data = np.load(paths("joint-office")[0] / "frame.npz")
    ids = data["ids"]
    np.testing.assert_array_equal(ids, np.load(B / "office/map.npz")["ids"])
    P = np.tile(np.eye(4), (len(ids), 1, 1))
    P[:, :3, 3], P[:, :3, :3] = data["xyz"], data["rot"]
    nodes = np.searchsorted(ids, hints())
    np.testing.assert_array_equal(ids[nodes], hints())
    extra = P[nodes].copy()
    extra[:, :3, :3] = np.diag([-1, -1, 1]) @ extra[:, :3, :3]
    return ids, np.concatenate([P, extra]), nodes


def build(site):
    tick = time.perf_counter()
    if site == "office":
        s = Sensor("office")
        ids, P, nodes = office_poses()
        source = Sensor("office")
        source.site = "audit_views"
        source.files = sorted((O / "rgb").glob("*.png"))
        add = np.load(O / "groups.npz")["target"] - 3034
        assert len(add) == len(nodes)
        groups = np.zeros(len(P), int)
    else:
        s = stream(site)
        ids = np.array(s.survey())
        add = []
        P = np.tile(np.eye(4), (len(ids), 1, 1))
        groups = np.arange(len(ids))
        if site.startswith("stairs"):
            from chain import estimate
            from rigid import image
            from sensors import reference

            last = None
            for j, i in enumerate(ids):
                current = reference(s, i), image(s, i)
                if last:
                    e = estimate(last[0], current[0], last[1], current[1], s.K)
                    if e["ok"]:
                        P[j] = P[j - 1] @ e["T"]
                        groups[j] = groups[j - 1]
                last = current
    templates, hashes = [], []
    refs = bank(s, ids)
    for i in ids:
        rgb = s.rgb(i)
        templates.append(patch(rgb, s.depth(i), s.K))
        hashes.append(fingerprint(rgb))
    if len(add):
        for i in add:
            rgb = source.rgb(i)
            z = np.load(O / f"{i:05}.npy").astype("f") * 0.001
            from paired import ref

            refs.append((len(refs), *ref(s, source, i + 3034)[1:]))
            templates.append(patch(rgb, z, s.K))
            hashes.append(fingerprint(rgb))
    obs = Observations(s.K, refs, templates, P, groups, len(ids))
    info = {
        "ids": ids,
        "extra": add,
        "hashes": hashes,
        "components": groups,
        "P": P,
        "K": s.K,
        "bytes": obs.bytes,
        "seconds": time.perf_counter() - tick,
    }
    return obs, info


def replay(site, names, training=False, prepared=None):
    cv2.setRNGSeed(42)
    obs, meta = build(site) if prepared is None else prepared
    save(site + "-bank", meta)
    print(site, len(obs.refs), meta["seconds"], flush=True)
    for name in names:
        q = stream(name)
        np.testing.assert_allclose(q.K, obs.K)
        rows = []
        dt = 1 / 8 if name == "studio" else 5 / 30 if name.startswith("stairs") else 0.5
        runs = {}
        if not training:
            w = json.loads(WEIGHTS.read_text())
            runs = {
                "graph": Passive(obs, w["all"], False),
                "fresh": Passive(obs, w["all"]),
            }
            if name == "studio":
                runs["slow"] = Passive(obs, w["all"])
        ids = range(1800) if name == "studio" else q.queries()
        for t, i in enumerate(ids):
            image = q.rgb(i)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            p, d, _ = features(q, i, "xfeat")
            start = time.perf_counter()
            top, hs = obs.search(gray, (p, d))
            row = {"i": i, "sha": fingerprint(image), "top": top, "h": hs}
            if not training:
                answers = {"pnp": compact(choose(hs))}
                if name == "new":
                    _, base = obs.search(gray, (p, d), len(meta["ids"]))
                    answers["original"] = compact(choose(base))
                for key in ("sparse", "all"):
                    ordered = rank(hs, w[key])
                    answers[key] = compact(select(obs, ordered)[0])
                for key, run in runs.items():
                    if key == "slow" and t % 4:
                        continue
                    if site == "global_ref":
                        run.reset()
                    h, trace = run.decide(
                        gray, p, ordered, dt if key != "slow" else 0.5
                    )
                    answers[key] = compact(h)
                    if key == "fresh":
                        row["trace"] = trace
                row["answers"] = answers
            row["h"] = [{k: v for k, v in h.items() if k != "matches"} for h in hs]
            row["seconds"] = time.perf_counter() - start
            rows.append(row)
            if t % 150 == 0:
                print(name, t, flush=True)
        save(
            name if prepared is None else site + "-" + name,
            {
                "rows": rows,
                "site": site,
                "dt": dt,
                "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
        )


def deploy():
    from passive import Guided

    package = OUT / "passive.npz"
    if sys.argv[1] == "pack":
        obs, _ = build("office")
        obs.export(package, json.loads(WEIGHTS.read_text())["all"])
        return
    start = time.perf_counter()
    if sys.argv[1] == "route":
        image = cv2.imread(sys.argv[2])
        if image is None:
            raise OSError(sys.argv[2])
        model = Guided(package, sys.argv[4] if len(sys.argv) > 4 else "base")
        result = model.step(image, 0.5, int(sys.argv[3]))
        save("route", result)
        print({k: v for k, v in result.items() if k != "ij"})
        return
    model = Guided(package)
    loading = time.perf_counter() - start
    q = stream("new")
    rows = []
    for i in q.queries():
        image = q.rgb(i)
        tick = time.perf_counter()
        ans = model.step(image, 0.5, 170 if i == 11 else None)
        rows.append(dict(**ans, ms=1000 * (time.perf_counter() - tick)))
    save(
        "live",
        {
            "rows": rows,
            "loading": loading,
            "bytes": package.stat().st_size,
            "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    if sys.argv[1] in ("pack", "route", "live"):
        deploy()
    elif sys.argv[1] == "train":
        replay("office", ["office", "office2"], True)
    else:
        replay(sys.argv[1], sys.argv[2:])
