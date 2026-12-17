"""Разделяем выбор адреса, локальный эллипсоид и отрицательное фотометрическое свидетельство."""

import json
import sys

import cv2
import numpy as np
from passive import Geometry, Observations, agreement, patch, peak, rank, select
from scipy.spatial.transform import Rotation
from scipy.special import expit
from score import label, write
from sequence import OUT, WEIGHTS, read, stream
from sequence_score import targets

W = json.loads(WEIGHTS.read_text())["all"]


def source(name):
    if name.startswith("corridor"):
        from field_score import gt
        from loris import OUT as path
        from loris import Corridor

        f = Corridor()
        q = Corridor(True, 2 if name.endswith("2") else 4)
        d = json.loads(path.with_name(name + ".json").read_text())
        T, lag = gt(f)
        Q, l = gt(q)
        assert (
            max(lag) <= 0.1
            and max(l) <= 0.1
            and not any(r["sha"] in d["hashes"] for r in d["rows"])
        )
        return d, d, T, Q
    d = read(name)
    m = read(d["site"] + "-bank")
    return d, m, *targets(name, d, m)


def leaders(name):
    d, _, T, Q = source(name)
    data = []
    for row, q in zip(d["rows"], Q, strict=True):
        if not row["h"]:
            continue
        h = rank(row["h"], W)[0]
        E = np.linalg.inv(q) @ T[h["j"]] @ h["T"]
        D = np.linalg.inv(E)
        delta = np.r_[D[:3, 3], Rotation.from_matrix(D[:3, :3]).as_rotvec()]
        F = np.zeros((6, 6))
        F[np.triu_indices(6)] = h["F"]
        F = F + np.triu(F, 1).T
        data.append((label(E)[0], expit(h["logit"]), delta, F, h["n"]))
    return data


def metric(data, shape=None):
    good, p, delta, F, n = map(np.array, zip(*data, strict=True))
    raw = np.einsum("ni,nij,nj->n", delta, F, delta)
    if shape is None:
        # Только правильная мода старого Office. Область не моделирует смену места.
        scale = np.quantile(raw[good], 0.95) / 12.592
        cov = np.cov(delta[good].T)
        u = raw[good] / n[good]
        per = np.quantile(u, 0.95) / 12.592
        return scale, cov, per
    scale, cov, per = shape
    local = np.linalg.pinv(F, hermitian=True)
    total = local + cov
    ell = np.einsum("ni,nij,nj->n", delta, np.linalg.inv(total), delta)

    def report(use):
        if not use.any():
            return {"n": 0}
        return {
            "n": use.sum(),
            "inside": [
                (x[use] <= 12.592).sum() for x in (raw, raw / scale, raw / n / per, ell)
            ],
            "sigma_cm": np.percentile(
                np.sqrt(np.trace(local[:, :3, :3], axis1=1, axis2=2))[use] * 100,
                [50, 90],
            ),
            "actual_cm": np.percentile(
                np.linalg.norm(delta[use, :3], axis=1) * 100, [50, 90]
            ),
        }

    return {
        "n": len(data),
        "brier": np.mean((p - good) ** 2),
        "prob": p.mean(),
        "rate": good.mean(),
        "correct": report(good),
        "wrong": report(~good),
        "confident_wrong": ((p >= 0.8) & ~good).sum(),
        "many": report(good & (n >= 30)),
        "few": report(good & (n < 30)),
    }


def noise(name, obs):
    from localize import verify
    from passive import information
    from sensors import bank
    from vision import features

    d, m, T, Q = source(name)
    if name.startswith("corridor"):
        from loris import Corridor

        f = Corridor()
        q = Corridor(True, 2)
        refs = bank(f, range(len(f.files)))
    else:
        q = stream(name)
        refs = (
            obs.refs if name in ("new", "hold") else bank(stream("stairs02"), m["ids"])
        )
    stats = []
    for row, Y in zip(d["rows"], Q, strict=True):
        if not row["h"]:
            continue
        h = rank(row["h"], W)[0]
        j = h["j"]
        E = np.linalg.inv(Y) @ T[j] @ h["T"]
        if not label(E)[0]:
            continue
        p, dsc, _ = features(q, row["i"], "xfeat")
        match = verify(refs[j], p, dsc, q.K, 0, 0.0)
        assert match and np.allclose(match["T"], h["T"], atol=1e-4)
        x = refs[j][4][np.array(match["matches"])[:, 0]]
        D = np.linalg.inv(E)
        delta = np.r_[D[:3, 3], Rotation.from_matrix(D[:3, :3]).as_rotvec()]
        cov = information(x, q.K, h["T"], propagate_noise=True)
        assert np.allclose(
            np.linalg.inv(cov[0])[np.triu_indices(6)], h["F"], rtol=1e-3, atol=0.02
        )
        stats.append([delta @ np.linalg.solve(s, delta) for s in cov])
    return {
        "n": len(stats),
        "inside": (np.array(stats) <= 12.592).sum(0),
        "median": np.median(stats, axis=0),
    }


def images(name, obs):
    d, m, T, Q = source(name)
    bank = Geometry(np.array(m["P"]), m["components"])
    if name.startswith("corridor"):
        from loris import Corridor

        f = Corridor()
        q = Corridor(True, 2 if name.endswith("2") else 4)
        K = q.K
    else:
        q = stream(name)
        K = q.K
        if name.startswith("stairs"):
            f = stream("stairs02")
    counts = {}
    for row, Y in zip(d["rows"], Q, strict=True):
        if not row["h"]:
            continue
        options = rank(row["h"], W)
        h = options[0]
        j = h["j"]
        if name in ("new", "hold"):
            template = obs.templates[j]
        else:
            i = m["ids"][j] if "ids" in m else j
            template = patch(f.rgb(i), f.depth(i), K)
        gray = cv2.cvtColor(q.rgb(row["i"]), cv2.COLOR_BGR2GRAY)
        variants = {"base": (template, gray, K)}
        if name in ("new", "hold"):
            shade = gray.copy()
            shade[:, 160:320] = np.roll(gray, 90, axis=0)[:, 160:320]
            intr = K.copy()
            intr[0, 2] += 5
            shadow = gray.copy()
            shadow[:, :240] //= 3
            variants.update(
                gamma=(template, (255 * (gray / 255) ** 2).astype("u1"), K),
                exposure=(template, np.minimum(255, gray * 1.8).astype("u1"), K),
                object=(template, shade, K),
                shadow=(template, shadow, K),
                shift=(template, gray, intr),
                depth=((template[0] * 1.05, template[1]), gray, K),
                half=((template[0][::2], template[1][::2]), gray, K),
            )
        for mode, (sample, pixels, intrinsic) in variants.items():
            n, r = agreement(sample, pixels, intrinsic, h["T"])
            if mode == "base":
                assert n == h["tiles"] and np.isclose(r, h["photo"], atol=1e-4)
            # Пересчитываем только лидера. Его прежнее место фиксировано.
            z = h["logit"] + W[-1] * (r - h["photo"]) + W[-2] * (n - h["tiles"]) / 24
            take = select(bank, [dict(h, logit=z), *options[1:]])[0] is not None
            good, bad = label(np.linalg.inv(Y) @ T[j] @ h["T"])
            entry = counts.setdefault(mode, [])
            entry.append(
                [
                    good,
                    bad,
                    take,
                    mode == "base"
                    and take
                    and peak(sample, pixels, intrinsic, h["T"]) >= 3,
                    r,
                ]
            )
    out = {}
    for mode, s in counts.items():
        a = np.array(s)
        good, bad, take, gate = a[:, :4].T.astype(bool)

        def report(use, good=good, bad=bad):
            return [use.sum(), (use & good).sum(), (use & bad).sum()]

        out[mode] = {
            "leader": report(take),
            "medians": [
                np.median(a[use, 4]) if use.any() else None for use in (good, ~good)
            ],
        }
        if mode == "base":
            out[mode]["peak"] = report(gate)
    return out


if __name__ == "__main__":
    cv2.setNumThreads(1)
    names = ["new", "hold", "stairs01", "stairs04", "corridor"]
    if "noise" in sys.argv:
        obs = Observations.load(OUT / "passive.npz")[0]
        data = {
            name: noise(name, obs)
            for name in ["new", "hold", "stairs01", "stairs04", "corridor2"]
        }
        print(data)
        write("noise", data)
        sys.exit()
    if "corridor2" in sys.argv:
        names = ["corridor2"]
    shape = metric(leaders("office") + leaders("office2"))
    obs = Observations.load(OUT / "passive.npz")[0] if "new" in names else None
    result = {"scale": shape[0], "sigma": np.sqrt(np.diag(shape[1])), "per": shape[2]}
    for name in names:
        result[name] = {
            "info": metric(leaders(name), shape),
            "photo": images(name, obs),
        }
        print(name, result[name]["photo"]["base"], flush=True)
    write("confidence" + ("2" if names == ["corridor2"] else ""), result)
