"""Pure bounded holonomic waypoint control for simulator experiments only."""

from __future__ import annotations
import math


def velocity_to_waypoint(
    x: float,
    y: float,
    yaw: float,
    gx: float,
    gy: float,
    target_yaw: float,
    speed: float,
) -> tuple[float, float, float]:
    """Proportional world displacement, rotated to body; yaw independent of motion."""
    if not 0 < speed <= 0.2:
        raise ValueError("Simulation speed outside bounds")
    dx, dy = gx - x, gy - y
    length = math.hypot(dx, dy)
    scale = min(0.7, speed / length) if length else 0
    wx, wy = dx * scale, dy * scale
    angle = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
    return (
        math.cos(yaw) * wx + math.sin(yaw) * wy,
        -math.sin(yaw) * wx + math.cos(yaw) * wy,
        max(-0.3, min(0.3, 0.7 * angle)),
    )
