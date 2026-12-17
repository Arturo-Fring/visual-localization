"""Общий банк локальных RGB-D опор и причинный выбор по входным RGB."""

import itertools

import cv2
import numpy as np
from localize import dictionary, propagate, verify, vlad
from rigid import UV, skew
from vision import angle, extract, lift, move


def patch(image, depth, K):
    """Разреженный шаблон для проверки вне набора ключевых точек."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x = lift(UV, depth, K)
    valid = (x[:, 2] > 0.25) & (x[:, 2] < 10)
    u, v = UV[valid].T
    return x[valid].astype("f"), gray[v, u]


def agreement(template, gray, K, T, *, detail=False):
    """Корреляция по областям видимой части. Пустые области не голосуют."""
    x, ref = template
    p = move(x, np.linalg.inv(T)) @ K.T
    u, v = np.rint(p[:, :2] / p[:, 2:].clip(0.1)).astype(int).T
    ok = (p[:, 2] > 0.25) & (u >= 0) & (u < 480) & (v >= 0) & (v < 360)
    u, v, z = u[ok], v[ok], p[ok, 2]
    # Ближайшая поверхность в блоке 4x4.
    cell = u // 4 + 120 * (v // 4)
    depth = np.full(120 * 90, np.inf)
    np.minimum.at(depth, cell, z)
    keep = z == depth[cell]
    a = ref[ok][keep].astype(float)
    b = gray[v, u][keep].astype(float)
    k = (u // 80 + 6 * (v // 90))[keep]

    def sums(x):
        return np.bincount(k, weights=x, minlength=24)

    n = np.bincount(k, minlength=24)
    den = n.clip(1)
    ab = sums(a * b) - sums(a) * sums(b) / den
    aa = sums(a**2) - sums(a) ** 2 / den
    bb = sums(b**2) - sums(b) ** 2 / den
    valid = (n >= 16) & (aa > 25 * n) & (bb > 25 * n)
    corr = ab[valid] / np.sqrt(aa[valid] * bb[valid])
    if detail:
        tiles = np.full(24, np.nan)
        tiles[valid] = corr
        return tiles
    return int(valid.sum()), float(np.median(corr)) if len(corr) else 0.0


def peak(template, gray, K, T):
    """В скольких областях положение лучше четырёх сдвинутых альтернатив."""
    tiles = agreement(template, gray, K, T, detail=True)
    rivals = []
    for dx, dy in [(12, 0), (-12, 0), (0, 12), (0, -12)]:
        other = K.copy()
        other[:2, 2] += [dx, dy]
        rivals.append(agreement(template, gray, other, T, detail=True))
    return int((tiles > np.max(rivals, axis=0)).sum())


def information(x, K, T, *, propagate_noise=False):
    """Локальное приближение для правого возмущения камеры [м, рад]."""
    q = move(x, np.linalg.inv(T))
    z = q[:, 2]
    J = np.zeros((len(z), 2, 3))
    J[:, 0, 0] = K[0, 0] / z
    J[:, 1, 1] = K[1, 1] / z
    J[:, :, 2] = -q[:, :2] * K.diagonal()[:2] / z[:, None] ** 2
    A = np.concatenate([-J, J @ skew(q)], axis=2).reshape(-1, 6)
    if not propagate_noise:
        return A.T @ A / 1.5**2
    # Для невзвешенного PnP линеаризуем тот же оцениватель, не меняя инлайеры.
    # Столбцы B — возмущения опорной точки от пикселя и дальности в её камере.
    B = np.zeros((len(x), 3, 3))
    B[:, 0, 0] = 1.5 * x[:, 2] / K[0, 0]
    B[:, 1, 1] = 1.5 * x[:, 2] / K[1, 1]
    B[:, :, 2] = x / x[:, 2:] * (0.008 + 0.002 * x[:, 2:] ** 2)
    L = J @ np.asarray(T)[:3, :3].T @ B
    G = np.linalg.pinv(A).reshape(6, len(x), 2).transpose(1, 0, 2)
    pixel = 1.5**2 * np.einsum("nik,njk->ij", G, G)
    effect = G @ L
    independent = pixel + np.einsum("nik,njk->ij", effect, effect)
    # Один и тот же сдвиг калибровки и масштаба глубины для всего опорного кадра.
    common = effect.sum(0)
    return pixel, independent, independent + common @ common.T


class Geometry:
    """Сравнение поз допустимо только внутри одной связной компоненты."""

    def __init__(self, poses, components):
        self.P, self.components = poses, components

    def close(self, a, b, dt=0.0):
        i, j = a["j"], b["j"]
        if self.components[i] != self.components[j]:
            return False
        D = np.linalg.inv(self.P[i] @ a["T"]) @ self.P[j] @ b["T"]
        return np.linalg.norm(D[:3, 3]) <= 0.5 + dt and angle(D) <= 20 + 90 * dt


class Observations(Geometry):
    def __init__(
        self, K, refs, templates, poses, components, base=None, *, encoder=None
    ):
        self.K, self.refs, self.templates = K, refs, templates
        super().__init__(poses, components)
        if encoder is None:
            self.code = dictionary(refs[:base])
            self.index = np.stack([vlad(r[3], self.code) for r in refs])
        else:
            self.code, self.index = encoder
        self.bytes = (
            self.index.nbytes
            + self.code.nbytes
            + sum(
                sum(a.nbytes for a in (*r[2:], *t))
                for r, t in zip(refs, templates, strict=True)
            )
        )

    def export(self, path, weights):
        """Сохраняем рабочую карту без RGB, журналов запросов и поз оценщика."""
        np.savez(
            path,
            K=self.K,
            P=self.P,
            components=self.components,
            code=self.code,
            index=self.index,
            offsets=np.cumsum([0] + [len(r[3]) for r in self.refs]),
            samples=np.cumsum([0] + [len(t[0]) for t in self.templates]),
            d=np.vstack([r[3] for r in self.refs]).astype("e"),
            x=np.vstack([r[4] for r in self.refs]),
            xyz=np.vstack([t[0] for t in self.templates]),
            gray=np.concatenate([t[1] for t in self.templates]),
            weights=weights,
        )

    @classmethod
    def load(cls, path):
        with np.load(path) as a:
            d, x = a["d"].astype("f"), a["x"]
            xyz, gray = a["xyz"], a["gray"]
            off, s = a["offsets"], a["samples"]
            refs = [
                (i, False, np.empty(0), d[l:r], x[l:r])
                for i, (l, r) in enumerate(itertools.pairwise(off))
            ]
            templates = [(xyz[l:r], gray[l:r]) for l, r in itertools.pairwise(s)]
            return cls(
                a["K"],
                refs,
                templates,
                a["P"],
                a["components"],
                encoder=(a["code"], a["index"]),
            ), a["weights"]

    def search(self, gray, keys, limit=None):
        uv, desc = keys
        sim = self.index[:limit] @ vlad(desc, self.code)
        top = np.argsort(-sim)[:8]
        candidates = []
        for rank, j in enumerate(top.tolist()):
            h = verify(self.refs[j], uv, desc, self.K, rank, sim[j])
            if h:
                h["ref"] = j
                h["tiles"], h["photo"] = agreement(
                    self.templates[j], gray, self.K, h["T"]
                )
                x = self.refs[j][4][np.array(h["matches"])[:, 0]]
                F = information(x, self.K, h["T"])
                h["F"] = F[np.triu_indices(6)].tolist()
                candidates.append(h)
        return top, candidates


def compact(h):
    if h is None:
        return None
    return {k: h[k] for k in ("j", "T", "n", "score")}


def evidence(h):
    return [
        np.log(h["n"]),
        np.sqrt(h["area"]),
        h["n"] / h["total"],
        h["err"],
        h["sim"],
        h["tiles"] / 24,
        h["photo"],
    ]


def rank(hs, weights):
    for h in hs:
        h["logit"] = float(np.dot([1, *evidence(h)], weights))
    return sorted(hs, key=lambda h: -h["logit"])


DEFAULT_LOGIT = np.log(4)


def select(bank, ordered, threshold=DEFAULT_LOGIT):
    if not ordered or ordered[0]["logit"] < threshold:
        return None, "weak"
    best = ordered[0]
    for h in ordered[1:]:
        if best["logit"] - h["logit"] < np.log(2) and not bank.close(best, h):
            return None, "ambiguous"
    return best, "single"


def reseed(prior, gray, bank):
    """Новые углы на прошлом RGB получают глубину из видимых шаблонов карты."""
    from localize import fit_pairs
    from optical import correspond
    from scipy.spatial import cKDTree

    last, h, _ = prior
    pairs = correspond(last, gray)
    if len(pairs) < 12:
        return
    j = h["j"]
    prev = bank.P[j] @ h["T"]
    rel = np.linalg.inv(prev) @ bank.P
    use = (bank.components == bank.components[j]) & (rel[:, 2, 2] > 0.5)
    delta = np.linalg.norm(rel[:, :3, 3], axis=1) + 2 * (1 - rel[:, 2, 2])
    ids = np.flatnonzero(use)
    ids = ids[np.argsort(delta[ids])[:3]]
    if not len(ids):
        return
    xyz = np.vstack([move(bank.templates[k][0], rel[k]) for k in ids])
    p = xyz[xyz[:, 2] > 0.25] @ bank.K.T
    if len(p) < 3:
        return
    distance, i = cKDTree(p[:, :2] / p[:, 2:]).query(pairs[:, :2], k=3)
    z = p[i, 2]
    depth = np.median(z, axis=1)
    valid = (distance[:, -1] < 9) & (np.ptp(z, axis=1) < 0.05 + 0.025 * depth)
    start, end = np.split(pairs[valid], 2, axis=1)
    if len(start) < 12:
        return
    rays = np.c_[start, np.ones(len(start))] @ np.linalg.inv(bank.K).T
    x = move(rays * depth[valid, None], np.asarray(h["T"]))
    idx = np.arange(len(x))
    result = fit_pairs((j, False, None, None, x), end, idx, idx, bank.K, 0, -2.0)
    if result and result["score"] >= 12 and result["area"] >= 0.04:
        result.update(ref=j, flow=True, renewed=True)
        return gray, result, end


class Passive:
    """История хранит проверенные привязки. Прогноз сам по себе не публикуется."""

    def __init__(self, bank, weights, flow=True, *, renew=False):
        self.bank, self.weights, self.flow = bank, weights, flow
        if renew not in (True, False, "fallback"):
            raise ValueError(renew)
        self.renew = renew
        self.reset()

    def reset(self):
        self.state = None
        self.confirmed = False
        self.age = 0.0

    def decide(self, gray, uv, ordered, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Нужен положительный интервал в секундах")
        if dt > 1.5:
            self.reset()
        bank = self.bank
        best, reason = select(bank, ordered)
        prior = self.state
        near = []
        if prior is not None:
            near = [
                h for h in ordered if h["logit"] >= 0 and bank.close(prior[1], h, dt)
            ]
        trace = {
            "confirmed": self.confirmed,
            "near": [h["j"] for h in near],
            "previous": compact(prior[1]) if prior else None,
        }
        consistent = best is not None and any(h is best for h in near)
        if self.confirmed and not consistent:
            candidate, _ = select(bank, near, 0)
            if candidate is not None:
                best, reason = candidate, "linked"
            elif self.flow and self.age + dt <= 1.5:
                modes = (False, True) if self.renew == "fallback" else (self.renew,)
                for new in modes:
                    if not new and prior[1].get("renewed"):
                        continue
                    proposal = (
                        reseed(prior, gray, bank)
                        if new
                        else propagate(prior, gray, bank.refs, bank.K)
                    )
                    if proposal:
                        h = proposal[1]
                        trace["renew" if new else "lk"] = compact(h)
                        if 2 * h["n"] - h["total"] > 1.645 * np.sqrt(
                            h["total"]
                        ) and bank.close(prior[1], h, dt):
                            self.age += dt
                            self.state = proposal
                            return h, dict(trace, reason="flow", age=self.age)
        self.confirmed = consistent or reason == "linked"
        self.state = (gray, best, uv) if best is not None else None
        self.age = 0.0
        return best, dict(trace, reason=reason, age=self.age)

    def step(self, image, dt):
        """BGR uint8 из OpenCV, без глубины, номера кадра или позы запроса."""
        if image.shape != (360, 480, 3) or image.dtype != np.uint8:
            raise ValueError("Нужен кадр BGR 480×360 uint8")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        p, d = extract(image, "xfeat")
        _, hs = self.bank.search(gray, (p, d.astype("e").astype("f")))
        return self.decide(gray, p, rank(hs, self.weights), dt)


class Guided:
    """Привязка результата локализации к выбранной версии STUDIO Office."""

    def __init__(self, path, profile="base", *, renew=False):
        from catalog import paths
        from profiles import read
        from route import Planner

        bank, weights = Observations.load(path)
        self.model = Passive(bank, weights, renew=renew)
        self.plan = Planner(profile, key="joint-office")
        n = len(self.plan.poses)
        np.testing.assert_array_equal(self.plan.poses, bank.P[:n])
        self.plan.poses = bank.P
        folder = read("joint-office", profile)[0]
        automatic = np.load(folder / "automatic.npz")
        self.plan.reasons = automatic["reason"]
        self.surface = {
            "floor": np.load(paths("joint-office")[0] / "auto.npz")["floor"],
            "known": automatic["known"],
        }

    def step(self, image, dt, goal=None):
        from decisions import projection
        from route import CELL

        h, trace = self.model.step(image, dt)
        result = {
            "pose": compact(h),
            "reason": trace["reason"],
            "place": None,
            "support": "unknown",
            "route": "not requested" if goal is None else "no localization",
        }
        if not h:
            return result
        support = projection(self.plan, h, surface=self.surface)
        result["support"] = support
        if support != "free":
            if goal is not None:
                result["route"] = "outside support"
            return result
        ij = self.plan.cell(self.plan.xy(h))
        result["place"] = int(self.plan.g["labels"][ij])
        if goal is not None:
            status, path = self.plan.plan(h, goal)
            result.update(route=status, goal=goal, ij=path)
            if path:
                assert self.plan.g["mask"][tuple(np.array(path).T)].all()
                labels = self.plan.g["labels"][tuple(np.array(path).T)]
                result.update(
                    meters=(len(path) - 1) * CELL,
                    top=labels[np.r_[True, np.diff(labels) != 0]].tolist(),
                )
        return result
