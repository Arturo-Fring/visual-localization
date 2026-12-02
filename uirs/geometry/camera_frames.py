"""Переход между системой link Gazebo и оптической системой ROS камеры."""

from __future__ import annotations

from uirs.research.free_camera import quaternion_from_rpy


def world_from_optical(pose: list[float]) -> list[list[float]]:
    """Вычислить T_world_optical из позы xyz/rpy камеры в мире.

    p_world = R_world_link R_link_optical p_optical + t_world_link.
    В Gazebo link: +X вперёд, +Y влево, +Z вверх. В ROS optical:
    +Z вперёд, +X вправо, +Y вниз. Столбцы R_link_optical равны
    (0,-1,0), (0,0,-1), (1,0,0); xyz измеряется в метрах, rpy в радианах.
    """
    x, y, z, qw = quaternion_from_rpy(*pose[3:])
    rotation = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)],
        [2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)],
        [2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)],
    ]
    return [[-row[1], -row[2], row[0], pose[i]]
            for i, row in enumerate(rotation)] + [[0, 0, 0, 1]]
