"""Проверка опубликованных чисел на обычном Python без кэша, GPU и NumPy."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "docs/lab_evidence/transfer"
data = json.loads((root / "combined.json").read_text())
assert not any(item["overlap"] for item in data["audit"].values())
for split in ("test", "stress", "frontier"):
    r = data[split]
    n = data["audit"][split]["n"]
    known = r["failures"]["known"]
    assert n == r["readback"]["pairs"] == r["readback"]["decision"]
    assert sum(a["inside"] for a in r["maps"].values()) == known
    assert (
        sum(a["oracle"]["all"] for a in r["maps"].values()) + r["failures"]["missing"]
        == known
    )
    print(f"\n{split} · {known} внутри из {n} кадров")
    print(
        f"{'Метод':18} {'Успех':>6} {'Выдано':>7} {'Грубые':>7} {'Вне':>5} {'Чужая':>6} {'Отказ внутри':>14}"
    )
    for name, row in r["methods"].items():
        assert sum(row["per_group"]) == row["joint"] <= row["address"] <= row["issued"]
        assert row["issued"] + row["miss"] == known + row["off"] + row["unknown"]
        print(
            f"{name:18}",
            *(
                f"{row[k]:{width}}"
                for k, width in zip(
                    ["joint", "issued", "gross", "off", "unknown", "miss"],
                    [6, 7, 7, 5, 6, 14],
                    strict=True,
                )
            ),
        )
    assert r["readback"]["output"] == r["methods"]["guard"]["issued"]
