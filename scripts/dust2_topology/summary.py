"""Печать сохранённого результата без окружений, GPU и весов."""

import json
from pathlib import Path

base = Path(__file__).resolve().parents[2] / "docs/lab_evidence/dust2-topology"
for site in ("mid", "court", "vault"):
    folder = base / site
    graph = json.loads((folder / "graph.json").read_text())
    swept = json.loads((folder / "swept.json").read_text())["graph"]
    series = json.loads((folder / "confirm.json").read_text())
    print(
        f"\n{site.upper()}    {len(graph['nodes'])} мест · {len(graph['parts'])} компонент хода · {len(graph['links'])} рёбер"
    )
    print(f"Модель корпуса прошла {swept['valid']} из {swept['total']} маршрутов")
    print("Серия       Кадров   PnP   Память   Резерв   >2 м*   Отказы*")
    for group, methods in series.items():
        n = len(methods["pnp"]["pass"]) * 150
        r = methods["directed"]
        print(
            f"{group:10}  {n:6}  {methods['pnp']['correct']:4}   {methods['speed']['correct']:6}   {r['correct']:6}   {r['gross']:5}    {n - r['accepted']:6}"
        )
print(
    "\nПервые три оценки — число верных ближайших мест. Звёздочка относится к резерву."
)
