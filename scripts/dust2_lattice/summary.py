"""Проверка зафиксированных результатов из Git, достаточно стандартной библиотеки."""

import hashlib
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2] / "docs/lab_evidence/dust2-lattice"


def read(name):
    return json.loads((E / (name + ".json")).read_text())


def main():
    report = read("diagnosis")
    audit = read("audit")
    profile = report["profile"]
    assert (
        hashlib.sha256((E / "online.npz").read_bytes()).hexdigest()
        == profile["model_sha256"]
    )
    assert profile["live_equal"] == 450
    for split, name in [("test", "neg_flow"), ("repeat", "risk_soft")]:
        result = read(split)
        meta = result["meta"]
        assert (
            meta["known"] + meta["outside"] + meta["unseen"] == meta["frames"] == 3600
        )
        assert audit[split][:2] == [3600, 3600]
        print(
            split,
            "· внутри",
            meta["known"],
            "· карта / адрес, также XY ≤25 см, грубые, вне, подмена карты, пропуск",
        )
        for k, r in result["methods"].items():
            v = r["0.8"]
            assert v["joint"] <= v["correct"] <= meta["known"] - v["miss"]
            assert v["accepted"] == meta["known"] - v["miss"] + v["off"]
            assert v["off"] == v["unseen"] + v["outside"]
            assert v["black_accept"] == 0
            assert sum(b[6] for b in v["blocks"]) == v["joint"]
            if k in (
                "strict",
                "neg_flow",
                "risk_single",
                "risk_sequential",
                "risk_soft",
                "post_pair_hard",
            ):
                print(
                    f"{k:20}",
                    *[
                        v[q]
                        for q in (
                            "correct",
                            "joint",
                            "gross",
                            "off",
                            "false_map",
                            "miss",
                        )
                    ],
                )
        winner = result["methods"][name]["0.8"]
        record = read("readback")[split]
        assert record["wrong"] == winner["accepted"] - winner["correct"]
        assert record["ticks"] == meta["frames"]
        assert report[split]["oracle"]["flow"] >= winner["joint"]
    assert read("cadence")["0"]["soft"] == [
        winner[k] for k in ("correct", "joint", "gross", "off", "false_map")
    ]
    print("Поток, мс · медиана и p95", *[round(t, 1) for t in profile["live_ms"][:2]])


if __name__ == "__main__":
    main()
