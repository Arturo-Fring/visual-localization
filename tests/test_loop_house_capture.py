"""Проверки аудита сенсорного захвата без Gazebo."""

import json
from pathlib import Path

import numpy as np
import pytest

from uirs.datasets.loop_house_capture import audit_capture, sha256


def test_capture_audit_checks_depth_gt_and_hash(tmp_path: Path) -> None:
    """Повреждение RGB обнаруживается, GT остаётся отдельным файлом."""
    config = {"scene_id": "loop_house_v1", "session_role": "reference",
              "world_sha256": "world", "width": 2, "height": 2,
              "views": [{"id": "reference_000", "pose": [0, 0, 1, 0, 0, 0],
                         "planned_place": "W0"}]}
    capture = tmp_path / "capture"
    sensor = capture / "views/reference_000"
    sensor.mkdir(parents=True)
    evaluation = capture / "evaluation"
    evaluation.mkdir()
    (capture / "config.json").write_text(json.dumps(config))
    (capture / "status.json").write_text(json.dumps({"status": "passed"}))
    (capture / "provenance.json").write_text(json.dumps({"world_sha256": "world"}))
    (capture / "camera.json").write_text(json.dumps({"K": [1, 0, 0, 0, 1, 0, 0, 0, 1],
        "width": 2, "height": 2, "near_m": .1, "far_m": 5}))
    (sensor / "rgb.png").write_bytes(b"rgb")
    np.save(sensor / "depth_m.npy", np.ones((2, 2), dtype=np.float32))
    row = {"id": "reference_000", "stamp_ns": 1,
           "rgb": "views/reference_000/rgb.png",
           "depth": "views/reference_000/depth_m.npy",
           "width": 2, "height": 2, "valid_depth_fraction": 1., "rgb_std": 4.,
           "sha256": {name: sha256(sensor / name)
                      for name in ("rgb.png", "depth_m.npy")}}
    (capture / "observations.json").write_text(json.dumps([row]))
    (evaluation / "reference_000.json").write_text(json.dumps({
        "id": "reference_000", "stamp_ns": 1,
        "actual_xyz_rpy": [0, 0, 1, 0, 0, 0]}))
    report = audit_capture(config, capture)
    assert report["frame_count"] == 1
    assert report["low_texture_frames_rgb_std_lt_10"] == ["reference_000"]
    (sensor / "rgb.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA mismatch"):
        audit_capture(config, capture)
