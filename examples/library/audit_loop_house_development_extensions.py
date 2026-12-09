"""Проверить два дополнительных development прохода, не читая test."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.library.audit_loop_house_captures import contact_sheet
from uirs.datasets.loop_house_capture import audit_capture


def run() -> dict:
    """Проверить SHA, позы, глубину и межсессионные RGB-дубликаты."""
    destination = ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr"
    destination.mkdir(parents=True, exist_ok=True)
    reports = {}
    hashes: dict[str, list[str]] = {}
    for role, job in (("development_reverse", "development-reverse"),
                      ("development_cross", "development-cross")):
        captures = sorted((ROOT / ".lab/queue" / f"loop-house-{job}-rgbd").glob("attempt-*/capture"))
        if not captures:
            raise FileNotFoundError(job)
        capture = captures[-1]
        config = json.loads((ROOT / "configs/scenarios" /
                             f"loop-house-camera-{role}.json").read_text())
        report = audit_capture(config, capture)
        contact_sheet(capture, report, destination / f"{role}-sheet.png")
        for view in report["views"]:
            hashes.setdefault(view["rgb_sha256"], []).append(f"{role}:{view['id']}")
        reports[role] = {"capture": str(capture), **report}
    initial = json.loads((ROOT / "docs/lab_evidence/2026-12-07/loop-house-capture/audit.json").read_text())
    for role in ("reference", "development"):
        for view in initial[role]["views"]:
            hashes.setdefault(view["rgb_sha256"], []).append(f"{role}:{view['id']}")
    reports["cross_session_identical_rgb"] = [ids for ids in hashes.values()
        if len({item.split(":", 1)[0] for item in ids}) > 1]
    (destination / "development-extensions-audit.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    return reports


if __name__ == "__main__":
    results = run()
    for role in ("development_reverse", "development_cross"):
        print(role, results[role]["frame_count"],
              results[role]["min_valid_depth_fraction"])
    print("cross_session_identical_rgb", len(results["cross_session_identical_rgb"]))
