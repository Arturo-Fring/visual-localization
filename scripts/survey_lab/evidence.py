"""Small machine-readable snapshots, no weights, photos, GT or local paths."""

import json
from pathlib import Path

from inputs import ROOT

OUT = Path("docs/lab_evidence/survey_lab")
VARIANTS = (
    "submaps",
    "thin",
    "full",
    "variable",
    "fixed",
    "schedule",
    "no_turn",
    "partial",
    "sgbm",
    "mono",
    "ffs",
    "masked",
)


def write(key, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (key + ".json")).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def collect():
    results = {}
    builds = {}
    for path in sorted(ROOT.glob("*/*/*.metrics.json")):
        if path.parent.name not in VARIANTS:
            continue
        row = json.loads(path.read_text())
        name = str(path.relative_to(ROOT)).split(".")[0]
        results[name] = row
        m = json.loads((path.parent / "summary.json").read_text())
        m["skipped"] = len(m["skipped"])
        m.setdefault("components", 1)
        builds[name.rsplit("/", 1)[0]] = m
    write("mapping", builds)
    write("metrics", results)
    write("route", json.loads((ROOT / "route.json").read_text()))
    write(
        "synthesis",
        {
            p.stem.split("-")[0]: json.loads(p.read_text())["summary"]
            for p in sorted(ROOT.glob("*-synthesis.json"))
        },
    )
    write(
        "legacy-relay",
        {
            p.stem: json.loads(p.read_text())
            for p in sorted(Path(".lab/relay/eval").glob("room-*.json"))
        },
    )


if __name__ == "__main__":
    collect()
