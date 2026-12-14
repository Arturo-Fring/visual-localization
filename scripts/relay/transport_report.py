"""Оценка после фиксации причинного алгоритма. В инференс модуль не импортируется."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from assess_relay import Audit
from atlas_links import atlas
from consensus import nearest
from metrics import evaluate
from report import lines, stream
from room_score import run as room
from scipy.spatial import cKDTree
from summary import interval
from transport_diag import measure
from variants import CONFIG
from visual import ROOT

DEST = Path("docs/lab_evidence/relay")


def separation():
    def hashes(name):
        return np.concatenate(
            [
                np.load(p)["hashes"]
                for p in sorted((ROOT / "features" / name).glob("????.npz"))
            ]
        )

    old = set()
    for tag in ("world", "train", "dev", "test", "stress", "noisy", "aug", "repeat"):
        old.update(hashes(tag))
    data = np.load(ROOT / "eval/blind.npz")
    truth = data["poses"]
    group = data["group"]
    kind = data["kind"]
    prior = np.vstack(
        [
            np.load(ROOT / f"eval/{s}.npz")["poses"]
            for s in ("world", "train", "dev", "test", "repeat")
        ]
    )
    assert cKDTree(prior).query(truth)[0].min() > 1e-8
    assert len(truth) == len(np.unique(truth, axis=0)) == 8640
    assert set(group) == set(np.load(ROOT / "eval/test.npz")["group"])
    assert len(set(zip(group[::96], kind[::96], strict=True))) == 90
    blackout = (kind == 2) & np.isin(np.arange(len(group)) % 96, np.arange(35, 43))
    dig = hashes("blind")
    assert set(dig[blackout]) == {hashlib.sha256(bytes(360 * 480 * 3)).hexdigest()}
    clean = dig[~blackout]
    assert not old.intersection(clean)
    duplicate = len(clean) - len(set(clean))
    assert duplicate == 0
    return {
        "images": len(dig),
        "clips": len(group) // 96,
        "components": len(set(group)),
        "blackout": int(blackout.sum()),
        "visible_duplicates": duplicate,
        "sha256_rgb_order": hashlib.sha256("".join(dig).encode()).hexdigest(),
    }


def stats(v):
    keep = v["accepted"]
    err = v["err"]
    return {
        "correct": int(v["correct"].sum()),
        "address": int(v["address"].sum()),
        "gross": int(v["gross"].sum()),
        "refused": int((~keep).sum()),
        "utility": int(v["reward"].sum()),
        "p90": round(float(np.percentile(err[keep], 90)), 4) if keep.any() else None,
    }


def outcomes(v, dt, kind):
    out = stats(v)

    def recovery(starts):
        delay = []
        for i in starts:
            end = i + 96 - i % 96
            hit = np.flatnonzero(v["correct"][i:end])
            if len(hit):
                delay.append(dt[i + 1 : i + hit[0] + 1].sum())
        return {
            "first": int(v["correct"][starts].sum()),
            "total": len(starts),
            "lost": len(starts) - len(delay),
            "p50_p90_max_s": np.percentile(delay, [50, 90, 100]).round(4).tolist()
            if delay
            else [],
        }

    index = np.arange(len(dt))
    blackout = (kind == 2) & (index % 96 >= 35) & (index % 96 < 43)
    out.update(
        transfer=recovery(index[96::96]),
        after_cover=recovery(index[(kind == 2) & (index % 96 == 43)]),
        covered_emissions=int(v["accepted"][blackout].sum()),
    )
    out["cost_1_5_10_20"] = [
        out["utility"] + (10 - k) * out["gross"] for k in (1, 5, 10, 20)
    ]
    out["per_kind"] = [stats({k: x[kind == j] for k, x in v.items()}) for j in range(3)]
    return out


def baseline(name, g, keys):
    s = np.load(ROOT / f"seq_{name}.npz")
    h = s["h"]
    a = Audit(name, h, s["lengths"])
    addr = np.array([nearest(g, int(r[0]), r[3:6]) for r in h])
    _, methods = evaluate(name, verbose=False)
    result = {}
    for key in keys:
        v = methods[key]
        take = v["accepted"]
        v["address"] = take & (addr[v["ids"]] == a.label)
        v["gross"] = take & (v["err"] > 2)
        result[key] = v
    return result


def original(name, g):
    r = np.load(ROOT / f"consensus_{name}.npz")
    ok = r["idx"] >= 0
    h = r["h"][ok]
    a = Audit(name, h, ok.astype(int))
    address = np.zeros(len(ok), bool)
    address[ok] = np.array([nearest(g, int(x[0]), x[3:6]) for x in h]) == a.label[ok]
    err = np.full(len(ok), np.inf)
    err[ok] = a.err
    reward = np.zeros(len(ok), int)
    reward[ok] = a.y
    return {
        "accepted": ok,
        "err": err,
        "address": address,
        "reward": reward,
        "correct": err <= 0.5,
        "gross": ok & (err > 2),
    }


def blind():
    g = atlas("closure")
    meta = np.load(ROOT / "eval/blind.npz")
    dt = np.load(ROOT / "blind/dt.npy")
    records = baseline(
        "blind",
        g,
        ["count", "frame", "plain", "unary", "space", "time", "graph", "filter_union"],
    )
    other = baseline("blind_12", g, ["unary", "filter"])
    records.update({k + "_12": v for k, v in other.items()})
    records["consensus"] = original("blind", g)
    for k in ["fresh", "full", "fresh1", "fresh_veto"]:
        records[k] = measure("blind", k)
    records["direct12"] = measure("blind_12", "direct12")
    v = records["fresh"]
    summary = {k: outcomes(row, dt, meta["kind"]) for k, row in records.items()}
    paired = {
        k: interval(v, records[k], meta["group"])
        for k in [
            "consensus",
            "filter_union",
            "unary_12",
            "graph",
            "fresh1",
            "fresh_veto",
            "direct12",
        ]
    }
    seq = np.load(ROOT / "seq_blind.npz")
    a = Audit("blind", seq["h"], seq["lengths"])
    oracle = np.full(len(dt), np.inf)
    np.minimum.at(oracle, a.rows, a.err)
    log = np.load(ROOT / "transport_blind_fresh.npz")
    probs = np.load(ROOT / "scores_blind_both.npz")["time"].mean(0)
    idx = log["winner"]
    confident = (idx >= 0) & (probs[np.arange(len(idx)), idx, 0] >= 0.99)
    evidence = {
        "oracle": int((oracle <= 0.5).sum()),
        "new_correct": int(((oracle > 0.5) & v["correct"]).sum()),
        "gross_frames": np.flatnonzero(v["gross"]).tolist(),
        "high_confidence": int(confident.sum()),
        "gross_high": int((confident & v["gross"]).sum()),
        "lost_correct": int((records["consensus"]["correct"] & ~v["correct"]).sum()),
        "gained_correct": int((~records["consensus"]["correct"] & v["correct"]).sum()),
    }
    for k in (1, 2, 3):
        m = v["reason"] == k
        evidence[str(k)] = stats({key: x[m] for key, x in v.items()})
    assert summary["fresh"]["covered_emissions"] == 0
    assert np.all(v["stats"][v["reason"] == 3, 1] >= 6)
    for key, val in summary.items():
        print(key, *list(val.values())[:6])
    print(evidence, flush=True)
    return {"results": summary, "paired": paired, "evidence": evidence}


def dev():
    g = atlas("closure")
    out = {}
    for s in ("test", "stress", "repeat", "dev", "noisy"):
        out[s] = {"consensus": stats(original(s, g))}
        for k in CONFIG:
            if k not in ("fresh1", "fresh_veto"):
                out[s][k] = stats(measure(s, k))
    for k in ("court", "office", "apartment_0"):
        case = room(k, True, "fresh")
        case["without_fresh"] = room(k, True, "full")["transport"]
        out[k] = case
    out["stream"] = stream("transport_stream.jsonl")
    logs = lines("transport_stream.jsonl")
    out["stream_sources"] = {
        k: sum(r["answer"] is not None and r["answer"]["source"] == k for r in logs)
        for k in ("registration", "alternative", "transport")
    }
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        data = {"blind": blind, "development": dev, "independence": separation}[name]()
        path = DEST / f"{name}.json"
        if path.exists():
            assert json.loads(path.read_text()) == data, path
        else:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
        print(path)
