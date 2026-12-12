"""Причинная проверка полезности топологии. Для каждой гипотезы один и тот же мелкий адрес."""

import json

import numpy as np
from field_data import METHODS, N_DIR, RINGS, D, H, P
from geometry_eval import borders
from localize import AtlasPlaces
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from tracker import replay

START = RINGS * N_DIR


def filter_views(model, score, allowed, sigma=0.30):
    # Движение неизвестно. Один и тот же рестарт и температурный параметр во всех опытах.
    t = np.exp(-0.5 * (cdist(model.xy, model.xy) / sigma) ** 2) * allowed
    t[t < 1e-6] = 0
    t = csr_matrix((t / t.sum(1, keepdims=True)).T)
    likelihood = np.exp((score - score.max(1, keepdims=True)) / 0.03)
    out = []
    for i, like in enumerate(likelihood):
        prior = (
            np.full(len(like), 1 / len(like))
            if i % 150 == 0
            else 0.99 * (t @ out[-1]) + 0.01 / len(like)
        )
        w = like * prior
        out.append(w / w.sum())
    return model.xy[np.argmax(np.array(out), axis=1)]


def infer():
    model = AtlasPlaces()
    scores = np.load(P / "similarity.npy")[START:]
    groups = dict(np.load(P / "groups.npz"))
    base = json.loads((P / "base.json").read_text())[START:]
    pred = {
        "salad": model.xy[scores.argmax(1)],
        "xy": filter_views(model, scores, 1),
        "fine": filter_views(
            model, scores, model.transition[model.part[:, None], model.part]
        ),
    }
    for key, h in groups.items():
        parent = h[model.part]
        adj = np.eye(max(h) + 1)
        a, b = np.nonzero(model.transition)
        adj[h[a], h[b]] = 1
        pred[key + "_adj"] = filter_views(model, scores, adj[parent[:, None], parent])
        pred[key + "_stay"] = filter_views(model, scores, parent[:, None] == parent)
    for name in ("base", *METHODS):
        data = (
            base
            if name == "base"
            else json.loads((P / f"rescue_{name}_1.json").read_text())[START:]
        )
        for mode in ("single", "speed", "graph", "cold"):
            pred[name + "_" + mode] = replay(model, data, mode)
    np.savez(P / "sequences.npz", **pred)


def evaluate():
    model = AtlasPlaces()
    probes = np.load(P / "eval/probes.npz")
    q = probes["xy"][START:]
    scale = probes["scale"]
    fine = model.place(q)
    # Отдельная строгая оценка. Проекция внешних кадров на ближайшее место может вводить в заблуждение.
    inside = model.z["labels"][tuple(model.m.cell(q).T)] >= 0
    groups = dict(np.load(P / "groups.npz"))
    preds = dict(np.load(P / "sequences.npz"))
    out = {}
    for k, p in preds.items():
        d = np.linalg.norm(q - p, axis=1) * scale
        finite = np.isfinite(d)
        exact = finite & (model.place(np.nan_to_num(p)) == fine)
        result = {
            "place": int(exact.sum()),
            "accepted": int(finite.sum()),
            "near": int((d < 0.25).sum()),
            "gross": int((d > 2).sum()),
            "pass": exact.reshape(-1, 150).sum(1).tolist(),
            "far_pass": (d > 2).reshape(-1, 150).sum(1).tolist(),
        }
        assigned = finite & (model.snap.query(np.nan_to_num(p))[0] <= 0.25)
        result.update(
            inside=int(inside.sum()),
            inside_exact=int((inside & exact).sum()),
            strict_inside=int((inside & exact & assigned).sum()),
            outside_assigned=int((~inside & assigned).sum()),
            outside_correct_reject=int((~inside & ~assigned).sum()),
        )
        # Отсчёт от искусственного скачка или потери трека без передачи сигнала алгоритму.
        result["reloc"] = [
            int(np.flatnonzero(np.r_[exact[j * 150 + 75 : (j + 1) * 150], True])[0])
            for j in (2, 7)
        ]
        out[k] = result
    shape = {}
    a = np.load(P / "attributes.npz")
    code = np.load(H / "eval/physical.npz")["code"]
    base = model.z["labels"]
    for k, h in groups.items():
        labels = np.where(base >= 0, h[base], -1)
        assert all(nd.label(labels == i)[1] == 1 for i in np.unique(h))
        actual = h[fine]
        chance = float(np.sum((np.bincount(actual) / len(q)) ** 2))
        rough = borders(labels, code)
        rough.update(
            chance=chance,
            switches=int(np.count_nonzero(np.diff(actual.reshape(-1, 150), axis=1))),
        )
        for attr in ("visual", "semantic", "predict"):
            val = a[attr]
            rough[attr] = float(
                sum(
                    np.sum((val[h == j] - val[h == j].mean(0)) ** 2)
                    for j in np.unique(h)
                )
                / len(h)
            )
        for mode in ("salad", "xy", "base_speed"):
            p = preds[mode]
            rough[mode] = int(
                (
                    np.isfinite(p).all(1) & (h[model.place(np.nan_to_num(p))] == actual)
                ).sum()
            )
        shape[k] = rough
    (P / "eval/sequence.json").write_text(
        json.dumps({"methods": out, "shape": shape}, indent=2) + "\n"
    )
    print(
        D.name,
        [
            (k, v["place"], v["gross"])
            for k, v in out.items()
            if k
            in (
                "salad",
                "xy",
                "fine",
                "g_stay",
                "gsvp_stay",
                "gsvp_adj",
                "base_single",
                "base_speed",
                "base_graph",
                "rotate_speed",
                "rotate_cold",
            )
        ],
    )


if __name__ == "__main__":
    infer()
    evaluate()
