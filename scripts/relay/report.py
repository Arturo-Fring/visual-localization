"""Компактные свидетельства. Эталон появляется только после неизменяемого журнала решений."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from assess_relay import Audit
from decide import pick, utility
from relations import pack
from scipy.spatial import cKDTree
from visual import ROOT, rotation


def load(p):
    return json.loads((ROOT / p).read_text())


def lines(p):
    return [json.loads(x) for x in (ROOT / p).read_text().splitlines()]


def stream(filename="interruptions.jsonl"):
    rows = lines(filename)
    assert len(rows) == 1440
    q = np.load(ROOT / "eval/repeat.npz")["poses"]
    d = np.load(ROOT / "eval/world.npz")["poses"][::6]
    truth = cKDTree(d[:, :3]).query(q[:, :3])[1]
    result = []
    for l, r in [(0, 160), (160, 640), (640, 800), (800, 1280), (1280, 1440)]:
        chunk = rows[l:r]
        scene = chunk[0]["scene"]
        assert all(x["scene"] == scene for x in chunk)
        dt = np.array([x["dt"] for x in chunk])
        item = {
            "scene": scene,
            "frames": r - l,
            "duration_s": round(dt.sum(), 3),
            "answers": sum(x["answer"] is not None for x in chunk),
        }
        if scene == "repeat":
            errors = np.full(len(chunk), np.inf)
            exact = 0
            for i, x in enumerate(chunk):
                a = x["answer"]
                if a is None:
                    continue
                ref = d[a["station"]]
                pos = ref[:3] + rotation(ref[3]) @ a["xyz"]
                errors[i] = np.linalg.norm(pos - q[x["i"], :3])
                exact += int(a["place"] == truth[x["i"]])
            good = np.flatnonzero(errors <= 0.5)
            item.update(
                correct=len(good),
                address=exact,
                gross=int(((errors > 2) & np.isfinite(errors)).sum()),
                recovery_s=round(dt[1 : good[0] + 1].sum(), 3) if len(good) else None,
            )
        result.append(item)
    return result


def diagnostic(name):
    seq = np.load(ROOT / f"seq_{name}.npz")
    h = seq["h"]
    a = Audit(name, h, seq["lengths"])
    masks = {
        "frame": (h[:, 2] == 0) & (h[:, 22] == 0),
        "direct_lk": h[:, 2] == 0,
        "union": h[:, 22] == 0,
        "all": h[:, 0] >= 0,
    }
    out = {"oracle": {k: int(a.oracle(v)[0]) for k, v in masks.items()}}
    result = np.load(ROOT / f"consensus_{name}.npz")
    accepted = result["idx"] >= 0
    v = Audit(name, result["h"][accepted], accepted.astype(int))
    c = result["h"][:, 0].astype(int)
    out["winning_station"] = int(((a.label == c) & accepted).sum())
    top = np.load(ROOT / f"matches/{name}.npz")["view"][:, 0] // 6
    out["eigenplaces_top1"] = int((a.label == top).sum())
    scores = np.load(ROOT / f"scores_{name}_both.npz")["time"].mean(0)
    _, valid = pack(h, seq["lengths"])
    idx, values = pick(utility(scores), valid)
    np.testing.assert_array_equal(np.where(values >= 0, idx, -1), result["idx"])
    assert not np.any(
        ~accepted & (np.load(ROOT / f"address_consensus_{name}.npy") >= 0)
    )
    prob = scores[accepted, idx[accepted], 0]
    out["high_confidence"] = {
        str(p): {
            "emitted": int(sum(prob >= p)),
            "wrong": int(sum((prob >= p) & (v.err > 0.5))),
            "gross": int(sum((prob >= p) & (v.err > 2))),
        }
        for p in (0.9, 0.99)
    }
    out["gross_frames"] = np.flatnonzero(accepted)[v.err > 2].tolist()
    out["dt_s"] = np.percentile(seq["dt"], [0, 50, 100]).round(5).tolist()
    out["equal_coverage"] = {}
    for suffix in ("", "_12"):
        table = load(f"eval/{name}{suffix}_both.json")
        for k in (
            ["plain", "unary", "time", "graph", "filter_union"]
            if not suffix
            else ["unary"]
        ):
            out["equal_coverage"][k + suffix] = {
                s: t
                for s, t in table[k].items()
                if s.startswith(("bad", "gross")) and s != "gross"
            }
    return out


def main(check):
    dest = Path("docs/lab_evidence/relay")
    d = np.load(ROOT / "eval/world.npz")
    meta = load("model.json")
    for k in ("layers", "checkpoint"):
        meta[k] = Path(meta[k]).name
    meta["survey_sha256"] = d["sha"].item()
    meta["weights_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.glob("both_time_*.pt"))
    }
    assert len(meta["weights_sha256"]) == 3
    table = load("eval/summary.json")
    extra = {s: diagnostic(s) for s in ("test", "stress", "repeat")}
    extra["stream"] = stream()
    extra["transfer"] = {}
    for s in ("office", "court", "apartment_0"):
        case = load(f"eval/room-{s}.json")
        case["stream_40"] = {
            "emitted": sum(x["answer"] is not None for x in lines(f"live-{s}.jsonl"))
        }
        extra["transfer"][s] = case
    dev = {}
    for split in ("dev", "noisy", "ood-office", "ood-apartment_0"):
        for model in ["both"] if split.startswith("ood") else ["clean", "both"]:
            k = split + "_" + model
            stats = load(f"eval/{k}.json")
            dev[k] = {
                name: {
                    p: stats[name][p] for p in ("correct", "gross", "reject", "utility")
                }
                for name in (
                    "frame",
                    "plain",
                    "unary",
                    "blind",
                    "space",
                    "time",
                    "graph",
                    "filter_union",
                )
            }
    links = {}
    for line in (ROOT / "addresses.txt").read_text().splitlines():
        k, n, wrong, alone, *scores = line.split()
        links[k] = {
            "edges": int(n),
            "bad": int(wrong),
            "isolated": int(alone),
            "addresses": {
                a: int(b) for a, b in zip(scores[::2], scores[1::2], strict=True)
            },
        }
    assert (
        links["closure"]["addresses"]["repeat"]
        == table["repeat"]["metrics"]["consensus"]["address"]
    )
    files = {
        "summary": table,
        "audit": extra,
        "controls": dev,
        "links": {"cycles": load("eval/links.json"), "variants": links},
        "separation": load("eval/separation.json"),
        "models": meta,
        "veto": {
            "columns": [
                "scene",
                "seconds",
                "correct",
                "address_base",
                "refused",
                "gross",
                "utility",
            ],
            "rows": [
                s.split() for s in (ROOT / "thresholds.txt").read_text().splitlines()
            ],
        },
    }
    for k, value in files.items():
        path = dest / (k + ".json")
        if check:
            previous = json.loads(path.read_text())
            if k == "summary":
                for key in ("first_ms", "ms"):
                    previous["live"].pop(key)
                    value["live"].pop(key)
            assert previous == value, path
        else:
            dest.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
    print(extra["stream"])


if __name__ == "__main__":
    main("--check" in sys.argv)
