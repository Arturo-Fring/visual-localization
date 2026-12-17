"""Абляции покрытия и стоимости индекса. Вход — только измеренные признаки и глубины."""

import json
import sys
import time
from collections import Counter

import numpy as np
from localize import dictionary, verify, vlad
from rigid import direct, summary
from sensors import B, Sensor, bank, folder
from vision import features


def cover(refs, K):
    # Один и тот же набор проверок для всех размеров визуальной опоры.
    mean = np.asarray([h[3].mean(0) for h in refs])
    mean -= mean.mean(0)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True).clip(1e-5)
    sim = mean @ mean.T
    results = []
    for i, r in enumerate(refs):
        options = {}
        proposals = list(range(max(0, i - 5), i)) + np.argsort(-sim[i, :i])[:3].tolist()
        for j in sorted(set(proposals)):

            def get(k):
                _, _, p, d, x = refs[k]
                return x, d, p

            a, b = get(j), get(i)
            h = direct(a, b)
            if not h:
                continue
            T, n, _, m = h
            s = summary(a, h)
            # Угол между лучами после компенсации поворота камеры.
            p = a[0][m[:, 0]]
            q = b[0][m[:, 1]] @ T[:3, :3].T
            cos = (p * q).sum(1) / np.linalg.norm(p, axis=1) / np.linalg.norm(q, axis=1)
            parallax = float(np.degrees(np.median(np.arccos(cos.clip(-1, 1)))))
            occupied = len(
                set(map(tuple, np.floor(b[2][m[:, 1]] / [120, 120]).astype(int)))
            )
            ratio = n / max(1, min(len(a[0]), len(b[0])))
            options[j] = (min(s["cells"], occupied), ratio, s["sigma_t"], parallax)
        results.append(options)
    return results


def select(rows, level):
    chosen = set()
    reasons = Counter()
    for i, options in enumerate(rows):
        usable = [s for j, s in options.items() if j in chosen]
        why = "unlinked"
        for name, fn in [
            ("spread", lambda v: v[0] >= 4),
            ("overlap", lambda v: v[1] >= 0.09 * level),
            ("uncertainty", lambda v: v[2] <= 0.04 / level),
            ("parallax", lambda v: v[3] <= 14 / level),
        ]:
            if not usable:
                break
            why = name
            usable = [s for s in usable if fn(s)]
        if not usable:
            chosen.add(i)
            reasons[why] += 1
    return sorted(chosen), dict(reasons)


def run(test):
    site = "office" if test == "office2" else test
    f = Sensor(site)
    q = Sensor(test, True)
    baseline = np.load(folder(site) / "map.npz")["ids"]
    frames = np.array(f.survey())
    references = bank(f, frames)
    ids = np.searchsorted(frames, baseline)
    queries = [features(q, i, "xfeat")[:2] for i in q.queries()]
    path = B / site / "coverage.json"
    if not path.exists():
        path.write_text(json.dumps(cover(references, f.K)))
    rows = [{int(k): v for k, v in row.items()} for row in json.loads(path.read_text())]
    specs = {
        "base": (ids, 512, 48, 8),
        "half": (ids[::2], 512, 48, 8),
        "prefix": (ids[ids < len(frames) // 2], 512, 48, 8),
    }
    reasons = {}
    for level in (0.5, 1, 1.5):
        name = "cover" + str(level)
        selected, reasons[name] = select(rows, level)
        specs[name] = (selected, 512, 48, 8)
    if test in ("apartment_0", "chess", "office", "1_xyz", "office2"):
        specs.update(
            small=(ids, 192, 48, 8),
            medium=(ids, 320, 48, 8),
            mean=(ids, 512, 0, 8),
            words16=(ids, 512, 16, 8),
            words96=(ids, 512, 96, 8),
            short=(ids, 512, 48, 3),
            long=(ids, 512, 48, 16),
        )
        if test in ("chess", "apartment_0"):
            specs["all"] = (range(len(frames)), 512, 48, 8)
    memo = {}
    for tag, (sub, n, w, k) in specs.items():
        dest = B / (test + "-search-" + tag + ".json")
        if dest.exists():
            continue
        begin = time.perf_counter()
        refs = [
            (j, False, p[:n], d[:n], x[:n])
            for j, i in enumerate(sub)
            for _, _, p, d, x in [references[i]]
        ]
        center = (
            dictionary(refs, w) if w else np.array([a[3].mean(0) for a in refs]).mean(0)
        )

        def describe(d, w=w, center=center):
            if w:
                return vlad(d, center)
            a = d.mean(0) - center
            return a / max(np.linalg.norm(a), 1e-6)

        index = np.stack([describe(a[3]) for a in refs])
        mb = (
            index.nbytes + center.nbytes + sum(a[3].nbytes + a[4].nbytes for a in refs)
        ) / 1e6
        setup = time.perf_counter() - begin
        trials = []
        cache = tag in ("base", "long", "short")
        for t, (p, d) in enumerate(queries):
            tic = time.perf_counter()
            sim = index @ describe(d[:n])
            top = np.argsort(-sim)[:k]
            retrieve = time.perf_counter() - tic
            hs = []
            runtime = retrieve
            for rank, i in enumerate(top):
                if not cache or (t, i) not in memo:
                    tic = time.perf_counter()
                    h = verify(refs[i], p[:n], d[:n], q.K, rank, sim[i])
                    elapsed = time.perf_counter() - tic
                    if h:
                        h["ref"] = int(i)
                    if cache:
                        memo[t, i] = h, elapsed
                else:
                    h, elapsed = memo[t, i]
                if h:
                    hs.append(h)
                runtime += elapsed
            trials.append(
                {
                    "i": q.queries()[t],
                    "attempts": top.tolist(),
                    "clip": t // 30,
                    "h": hs,
                    "retrieval": retrieve,
                    "search": runtime,
                }
            )
        covered = set(sub)
        support = sum(
            any(
                j in covered
                and v[0] >= 4
                and v[1] >= 0.09
                and v[2] <= 0.04
                and v[3] <= 14
                for j, v in r.items()
            )
            for i, r in enumerate(rows)
            if i not in covered
        )
        record = {
            "ids": frames[list(sub)].tolist(),
            "covered": len(covered) + support,
            "seen": len(frames),
            "reasons": reasons.get(tag),
            "setup": setup,
            "mb": mb,
            "rows": trials,
        }
        dest.write_text(json.dumps(record))
        print(test, tag, len(sub), round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
