"""Сверка контрольной геометрии и маршрутов. Не импортировать из планировщика."""

import json

from cache_guard import digest


def checked_sweep(folder, tag="graph"):
    """Равное число рёбер не означает, что Blender проверял тот же путь."""
    index = folder / "eval/graph_hashes.json"
    graph = folder / f"{tag}.json"
    if not index.is_file() or json.loads(index.read_text()).get(tag) != digest(graph):
        raise ValueError(
            f"{graph} не соответствует проверке Blender. Повторите physics.py"
        )
    name = "sweep.json" if tag == "graph" else f"sweep_{tag}.json"
    rows = json.loads((folder / "eval" / name).read_text())
    status = {(a, b): s for a, b, s in rows}
    edges = json.loads(graph.read_text())["links"]
    if (
        len(rows) != len(edges)
        or len(status) != len(rows)
        or set(status) != {(e["a"], e["b"]) for e in edges}
    ):
        raise ValueError(f"Неполная проверка рёбер {tag}")
    return status
