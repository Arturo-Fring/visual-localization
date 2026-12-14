"""Сверка потокового подтверждения адреса с пакетным экспериментом."""

import json
from pathlib import Path

import numpy as np
from acquisition import policies
from visual import ROOT


def check():
    out = {}
    for tag, n, name in [("cut", 192, "guarded"), ("east", 384, "guarded-east")]:
        v = policies(tag)["spatial"]
        log = [
            json.loads(line)
            for line in (ROOT / f"{name}.jsonl").read_text().splitlines()
        ]
        assert len(log) == n
        a = np.load(ROOT / f"transport_{tag}_fresh.npz")["address"]
        values = [x["answer"]["place"] if x["answer"] else -1 for x in log]
        expected = np.where(v[:n], a[:n], -1)
        out[tag] = {
            "frames": len(log),
            "waiting": sum(x["waiting"] for x in log),
            "emitted": sum(x >= 0 for x in values),
            "equal": int(np.sum(values == expected)),
        }
    print(out)
    path = Path("docs/lab_evidence/relay/guarded.json")
    if path.exists():
        assert out == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    check()
