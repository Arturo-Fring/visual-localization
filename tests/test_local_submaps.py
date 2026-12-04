"""Проверки радиуса и бюджета локальных RGB-D подкарт."""

import numpy as np
from uirs.maps.local_submaps import group_by_distance
from uirs.maps.rgbd_surfaces import RgbdView


def test_group_by_distance_keeps_each_view_once() -> None:
    """Ограничить размер групп без потери или повторного учёта наблюдений."""
    views = []
    for index, x in enumerate((0., .2, .4, 2.)):
        pose = np.eye(4)
        pose[0, 3] = x
        views.append(RgbdView(str(index), np.zeros((2, 2, 3), dtype=np.uint8),
                              np.ones((2, 2)), np.eye(3), pose))
    groups = group_by_distance(views, radius_m=.5, max_views=2)
    assert [len(group.views) for group in groups] == [2, 1, 1]
    assert sorted(view.name for group in groups for view in group.views) == ["0", "1", "2", "3"]
