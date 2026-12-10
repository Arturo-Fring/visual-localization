"""Контракты выбора новых камерных поз из статически отсеянной карты."""

import json
from pathlib import Path

import numpy as np

from scripts.lab_select_bookstore_coverage_views import select_views


def test_selected_centres_avoid_collision_and_keep_four_headings(tmp_path: Path) -> None:
    """Разные компоненты дают разные центры, каждый с четырьмя направлениями."""
    safe = np.zeros((12, 12), dtype=bool)
    safe[1:5, 1:5] = True
    safe[7:11, 7:11] = True
    collision = np.zeros_like(safe)
    collision[2, 2] = True
    comparison = tmp_path / "comparison.npz"
    np.savez_compressed(comparison, rgbd_candidate=safe,
                        collision_inflated=collision,
                        resolution_m=.25, origin_xy_cell=[0, 0])
    world = tmp_path / "worlds/scene.world"
    world.parent.mkdir()
    world.write_text("world")
    config_path = tmp_path / "config.json"
    result = select_views(comparison, world, config_path,
                          tmp_path / "output", counts=(1, 1), min_margin_m=.25)
    config = json.loads(config_path.read_text())
    assert result["views"] == 8
    assert len({tuple(row["xy_m"]) for row in result["selected"]}) == 2
    assert all(not collision[tuple(row["cell"])] for row in result["selected"])
    assert config["minimum_world_models"] == 139
    assert config["require_nonblank_rgbd"] is True
    assert config["resource_paths"] == [str(world.parents[1].resolve())]
