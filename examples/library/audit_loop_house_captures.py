"""Проверить два открытых split Loop House и сохранить компактные свидетельства."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw

from uirs.datasets.loop_house_capture import audit_capture


def latest_capture(role: str) -> Path:
    """Взять последнюю успешную попытку указанной роли, не читая test."""
    folder = ROOT / ".lab/queue" / f"loop-house-{role}-rgbd"
    attempts = sorted(folder.glob("attempt-*/capture"))
    if not attempts:
        raise FileNotFoundError(f"Нет захвата {role}")
    return attempts[-1]


def contact_sheet(capture: Path, report: dict, output: Path) -> None:
    """Показать шесть кадров по маршруту, включая недостаточно текстурные."""
    views = report["views"]
    indices = sorted(set([0, len(views)//5, 2*len(views)//5,
                          3*len(views)//5, 4*len(views)//5, len(views)-1]))
    canvas = Image.new("RGB", (3*300, 2*255), "white")
    draw = ImageDraw.Draw(canvas)
    for slot, index in enumerate(indices):
        view = views[index]
        path = capture / "views" / view["id"] / "rgb.png"
        picture = Image.open(path).convert("RGB")
        picture.thumbnail((300, 225))
        x, y = (slot % 3)*300, (slot // 3)*255
        canvas.paste(picture, (x, y))
        draw.text((x+5, y+227), f"{view['id']}  {view['planned_place']}  std={view['rgb_std']:.1f}",
                  fill="black")
    canvas.save(output)


def run(roles: tuple[str, ...] = ("reference", "development")) -> dict:
    """Аудировать открытые сессии, не раскрывая test."""
    if not roles or set(roles) - {"reference", "development", "calibration"}:
        raise ValueError("Аудит test-сессии запрещён до фиксации протокола")
    evidence = ROOT / "docs/lab_evidence/2026-12-07/loop-house-capture"
    evidence.mkdir(parents=True, exist_ok=True)
    reports = {}
    hashes: dict[str, list[str]] = {}
    for role in roles:
        config = json.loads((ROOT / "configs/scenarios" /
                             f"loop-house-camera-{role}.json").read_text())
        capture = latest_capture(role)
        report = audit_capture(config, capture)
        for view in report["views"]:
            hashes.setdefault(view["rgb_sha256"], []).append(f"{role}:{view['id']}")
        contact_sheet(capture, report, evidence / f"{role}-sheet.png")
        reports[role] = {"capture": str(capture), **report}
    reports["cross_session_identical_rgb"] = [ids for ids in hashes.values()
        if len({item.split(":", 1)[0] for item in ids}) > 1]
    (evidence / "audit.json").write_text(json.dumps(reports, ensure_ascii=False,
                                                 indent=2) + "\n")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-calibration", action="store_true")
    args = parser.parse_args()
    selected = (("reference", "development", "calibration") if args.include_calibration
                else ("reference", "development"))
    for name, result in run(selected).items():
        if name == "cross_session_identical_rgb":
            print(name, len(result))
            continue
        print(name, result["frame_count"], result["min_valid_depth_fraction"],
              len(result["low_texture_frames_rgb_std_lt_10"]))
