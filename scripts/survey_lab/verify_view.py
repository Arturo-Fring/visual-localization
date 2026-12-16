"""Read back actual entities and indices, not just file sizes."""

import json
from pathlib import Path

from rerun.experimental import RrdReader

ROOT = Path(".lab/survey_lab/rerun")
for path in sorted(ROOT.glob("*.rrd")):
    if ".tmp" in path.name:
        continue
    index = path.with_suffix(".cases.json")
    if index.exists():
        axis = "запрос"
        tracks = ["/decision", "/matches", "/candidates", "/rgb", "/history", "/chosen"]
        n = sum(map(len, json.loads(index.read_text()).values()))
    elif path.stem == "mixed":
        axis = "поток"
        tracks = ["/stream", "/source", "/result", "/error/online", "/error/focal"]
        n = 290
    elif path.stem == "stations":
        axis = "станция"
        tracks = [
            "/station",
            "/info",
            "/votes",
            "/virtual",
            "/depth",
            "/локально/опоры",
        ]
        n = 124
    elif path.stem.startswith("edges-"):
        axis = "ребро"
        tracks = ["/pair", "/test"]
        n = len(json.loads(path.with_suffix(".json").read_text()))
    elif path.stem.startswith("map-"):
        axis = None
        tracks = [
            "/зал/карта/срез",
            "/зал/признаки",
            "/зал/высота",
            "/зал/компоненты",
            "/guide",
            "/layers",
        ]
        n = 1
    else:
        continue
    ids = {key: set() for key in tracks}
    for chunk in RrdReader(str(path)).store().stream():
        key = str(chunk.entity_path)
        if key not in ids:
            continue
        batch = chunk.to_record_batch()
        if not axis:
            ids[key].add(0)
        elif axis in batch.schema.names:
            ids[key].update(batch.column(axis).to_numpy())
    for key, found in ids.items():
        assert found == set(range(n)), (path, key, len(found), n)
    print(path.stem, n, len(tracks))
