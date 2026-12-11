from pathlib import Path
from types import SimpleNamespace
import struct

import numpy as np


def test_depth_decodes_row_stride_and_big_endian_millimeters(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from lab_bookstore import _depth

    msg = SimpleNamespace(encoding="16UC1", height=2, width=2, step=6, is_bigendian=1,
                          data=struct.pack(">6H", 750, 1500, 0, 2250, 3000, 0))
    np.testing.assert_allclose(_depth(msg), [[.75, 1.5], [2.25, 3.0]], atol=1e-6)


def test_pnp_transform_is_reference_to_query(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from lab_bookstore import errors, metric_pose

    world_from_reference = metric_pose(np.eye(3), np.array([3, 0, 0]))
    query_from_reference = metric_pose(np.eye(3), np.array([-1, 0, 0]))
    predicted = world_from_reference @ np.linalg.inv(query_from_reference)
    assert errors(predicted, metric_pose(np.eye(3), np.array([4, 0, 0]))) == [0, 0]


def test_planar_base_motion_preserves_rigid_camera_mount(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from lab_bookstore import metric_pose, planar_camera_poses

    mount = metric_pose(np.eye(3), np.array([.24, 0, .30]))
    tilted = metric_pose(np.eye(3), np.array([1.0, .2, .40])) @ mount
    expected = metric_pose(np.eye(3), np.array([1.0, .2, 0])) @ mount
    np.testing.assert_allclose(planar_camera_poses(np.stack([mount, tilted]), mount), [mount, expected])
