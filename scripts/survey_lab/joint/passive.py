"""Общий банк локальных RGB-D опор и причинный выбор по входным RGB."""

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


def agreement(template, gray, K, T):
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
    return int(valid.sum()), float(np.median(corr)) if len(corr) else 0.0


def information(x, K, T):
    """Локальное приближение для правого возмущения камеры [м, рад]."""
    q = move(x, np.linalg.inv(T))
    z = q[:, 2]
    J = np.zeros((len(z), 2, 3))
    J[:, 0, 0] = K[0, 0] / z
    J[:, 1, 1] = K[1, 1] / z
    J[:, :, 2] = -q[:, :2] * K.diagonal()[:2] / z[:, None] ** 2
    A = np.concatenate([-J, J @ skew(q)], axis=2).reshape(-1, 6)
    return A.T @ A / 1.5**2


class Observations:
    def __init__(self, K, refs, templates, poses, components, base=None):
        self.K, self.refs, self.templates = K, refs, templates
        self.P, self.components = poses, components
        self.code = dictionary(refs[:base])
        self.index = np.stack([vlad(r[3], self.code) for r in refs])
        self.bytes = (
            self.index.nbytes
            + self.code.nbytes
            + sum(
                sum(a.nbytes for a in (*r[2:], *t))
                for r, t in zip(refs, templates, strict=True)
            )
        )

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

    def close(self, a, b, dt=0.0):
        i, j = a["j"], b["j"]
        if self.components[i] != self.components[j]:
            return False
        D = np.linalg.inv(self.P[i] @ a["T"]) @ self.P[j] @ b["T"]
        return np.linalg.norm(D[:3, 3]) <= 0.5 + dt and angle(D) <= 20 + 90 * dt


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


def select(bank, ordered, threshold=np.log(4)):
    if not ordered or ordered[0]["logit"] < threshold:
        return None, "weak"
    best = ordered[0]
    for h in ordered[1:]:
        if best["logit"] - h["logit"] < np.log(2) and not bank.close(best, h):
            return None, "ambiguous"
    return best, "single"


class Passive:
    """История хранит проверенные привязки. Прогноз сам по себе не публикуется."""

    def __init__(self, bank, weights, flow=True):
        self.bank, self.weights, self.flow = bank, weights, flow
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
                proposal = propagate(prior, gray, bank.refs, bank.K)
                if proposal:
                    h = proposal[1]
                    trace["lk"] = compact(h)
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
