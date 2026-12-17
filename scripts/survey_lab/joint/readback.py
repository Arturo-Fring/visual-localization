"""Сверка записей с фактическими номерами запросов, станций и проверок."""

import json
from pathlib import Path

import numpy as np
from rerun.experimental import RrdReader

B = Path(".lab/survey_lab/joint")
results = {}
for site in ("office", "apartment_0", "office2"):
    ref = B / ("office" if site == "office2" else site)
    m = np.load(ref / "map.npz")
    axes = {
        "queries": (
            "запрос",
            len(json.loads((B / (site + "-decisions.json")).read_text())["rows"]),
            ["/ответ", "/оценки", "/пары", "/запрос", "/опора", "/поддержка/инлайеры"],
        ),
        "map-base": (
            None,
            1,
            [
                "/итог",
                "/места",
                "/зал/комната/срез",
                "/зал/станции",
                "/зал/план/путь",
                "/зал/допуск/препятствие",
            ],
        ),
    }
    if site != "office2":
        links = json.loads((ref / "links.json").read_text())
        extra = sum(
            v["reason"] != "accepted"
            for v in json.loads((ref / "review.json").read_text())
        )
        samples = extra + len(range(0, len(links), max(1, len(links) // 60)))
        axes.update(
            stations=(
                "станция",
                len(m["ids"]),
                [
                    "/кадр",
                    "/дальность",
                    "/локально/поверхности",
                    "/окружение",
                    "/свойства",
                ],
            ),
            edges=("пример", samples, ["/замер", "/пара", "/зал/пара/узлы"]),
        )
    for mode, (axis, n, paths) in axes.items():
        path = B / "rerun" / (site + "-" + mode + ".rrd")
        found = {p: set() for p in paths}
        for chunk in RrdReader(str(path)).store().stream():
            key = str(chunk.entity_path)
            if key not in found:
                continue
            batch = chunk.to_record_batch()
            if not axis:
                found[key].add(0)
            elif axis in batch.schema.names:
                found[key].update(batch.column(axis).to_numpy())
        for p, idx in found.items():
            assert idx == set(range(n)), (path, p, len(idx), n)
        results[path.stem] = {"count": n, "bytes": path.stat().st_size, "paths": paths}
        print(path.stem, n, flush=True)
Path("docs/lab_evidence/joint/rerun.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=1) + "\n"
)
