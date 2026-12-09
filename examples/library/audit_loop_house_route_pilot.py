"""Проверить динамический маршрут виртуального youBot и нарисовать GT-траекторию."""

from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def segment_error(position: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Евклидово отклонение XY от конечного отрезка маршрута, в метрах."""
    direction = end - start
    u = float(np.clip(np.dot(position-start, direction) /
                      np.dot(direction, direction), 0, 1))
    return float(np.linalg.norm(position - (start + u*direction)))


def audit(attempt: Path, destination: Path) -> dict:
    """Сверить checkpoint, sensor/GT разделение и сохранённый путь."""
    queue_status = json.loads((attempt / "status.json").read_text())
    capture = attempt / "capture"
    capture_status = json.loads((capture / "status.json").read_text())
    if queue_status["status"] != "passed" or capture_status["status"] != "passed":
        raise ValueError("Пилот не завершился с двумя статусами passed")
    resources = json.loads((capture / "resources.json").read_text())
    config = json.loads((capture / "config.json").read_text())
    certificate = json.loads(Path(config["certificate"]).read_text())
    route_id = config["route_id"]
    waypoints = np.asarray(certificate["routes"][route_id]["waypoints"], dtype=float)
    samples = json.loads((capture / "motion-evaluation-only.json").read_text())
    checkpoint = json.loads((capture / "waypoint-checkpoint.json").read_text())
    if checkpoint["reached"] != checkpoint["total"] or not samples:
        raise ValueError("Маршрут не дошёл до конца")
    errors = [segment_error(np.array([row["x"], row["y"]]),
                            waypoints[row["segment"]-1, :2],
                            waypoints[row["segment"], :2])
              for row in samples]
    session = capture / "recordings" / config["run_id"]
    with (session / "derived/frames.csv").open() as stream:
        frames = sum(1 for _ in csv.DictReader(stream))
    if not (session / "sensors.bag").is_file() or not (session / "ground_truth.bag").is_file():
        raise ValueError("Нет раздельных sensor и GT bag")
    report = {"queue_status": queue_status["status"],
              "capture_status": capture_status["status"],
              "world_sha256": config["world_sha256"],
              "route_nodes": certificate["routes"][route_id]["node_ids"],
              "sample_count": len(samples), "exported_rgb_frames": frames,
              "max_cross_track_error_m": max(errors),
              "p95_cross_track_error_m": float(np.quantile(errors, .95)),
              "final_xy_m": [samples[-1]["x"], samples[-1]["y"]],
              "final_target_distance_m": float(np.linalg.norm(
                  np.array([samples[-1]["x"], samples[-1]["y"]]) - waypoints[-1, :2])),
              "route_sim_seconds": samples[-1]["stamp"] - samples[0]["stamp"],
              "wall_seconds": queue_status["elapsed_wall_s"],
              "peak_container_rss_gib": max(
                  (row["rss_sum_bytes"] for row in resources), default=0) / 2**30,
              "peak_device_vram_mib": queue_status.get("peak_sampled_device_vram_mib"),
              "sensor_bag_bytes": (session / "sensors.bag").stat().st_size,
              "ground_truth_bag_bytes": (session / "ground_truth.bag").stat().st_size}
    destination.mkdir(parents=True, exist_ok=True)
    stem = "route-pilot-reverse" if route_id == "pilot_reverse" else "route-pilot"
    (destination / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False,
                                                    indent=2) + "\n")
    trajectory = np.asarray([[row["x"], row["y"]] for row in samples])
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(waypoints[:, 0], waypoints[:, 1], "k--o", label="План")
    axes[0].plot(trajectory[:, 0], trajectory[:, 1], color="tab:blue", label="GT")
    axes[0].set(ylabel="Y, м", title="Loop House: пилотный маршрут youBot",
                ylim=(waypoints[0, 1]-.12, waypoints[0, 1]+.12))
    axes[0].legend()
    axes[1].plot(trajectory[:, 0], errors, color="tab:orange")
    axes[1].axhline(.09, color="tab:red", linestyle="--", label="Порог 0,09 м")
    axes[1].set(xlabel="X, м", ylabel="Отклонение, м", ylim=(0, .1))
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=.3)
    figure.tight_layout()
    figure.savefig(destination / f"{stem}.png", dpi=150)
    plt.close(figure)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    job = "loop-house-route-pilot-reverse" if args.reverse else "loop-house-route-pilot"
    attempts = sorted((ROOT / ".lab/queue" / job).glob("attempt-*"))
    print(json.dumps(audit(attempts[-1],
                          ROOT / ("docs/lab_evidence/2026-12-09/loop-house-vpr" if args.reverse
                                  else "docs/lab_evidence/2026-12-07/loop-house-capture")),
                     ensure_ascii=False, indent=2))
