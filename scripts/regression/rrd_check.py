"""Проверка содержимого обеих записей по потокам Rerun, включая конец проезда."""

import json
from pathlib import Path

from rerun.experimental import RrdReader

out = {}
for tag, keys in [
    (
        "audit",
        [
            "таблица",
            "гипотезы",
            "досъёмка",
            "база",
            "salad",
            "oracle",
            "стадия",
            "зал/локально",
            "затраты/онлайн",
            "доля/joint",
        ],
    ),
    ("legacy", ["зал/ответы", "решение"]),
]:
    path = Path(".lab/regression/rerun") / (tag + "-office.rrd")
    found = {"/" + k: set() for k in keys + ["rgb"]}
    layers = set()
    for chunk in RrdReader(str(path)).store().stream():
        key = str(chunk.entity_path)
        layers.add(key)
        if key in found:
            batch = chunk.to_record_batch()
            if "кадр" in batch.schema.names:
                found[key].update(batch.column("кадр").to_numpy())
    assert "/зал/комната/срез" in layers
    if tag == "audit":
        for k in [
            "оригинал/срез/атлас",
            "путь/Дейкстра",
            "станции",
            "связи/chain",
            "места/цвет",
            "направления",
            "joint",
            "balanced",
            "сейчас/поза_target",
        ]:
            assert "/зал/" + k in layers, k
    for key, ids in found.items():
        assert ids == set(range(450)), (key, len(ids))
    out[tag] = {
        "bytes": path.stat().st_size,
        "frames": 450,
        "checked": list(found),
        "entities": len(layers),
    }
Path("docs/lab_evidence/regression/rrd.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1) + "\n"
)
