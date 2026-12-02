"""Метрическая оптимизация графа поз с отдельной системой координат компонент."""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from uirs.geometry.pose_edges import RelativePoseEdge
from uirs.research.pose_map import integrate_pose_forest


def optimize_pose_graph(
    ids: list[str],
    edges: list[dict],
    translation_sigma: float = 0.1,
    rotation_sigma: float = 0.1,
) -> dict:
    """Минимизировать невязки относительных поз в метрах и радианах.

    X_i переводит камеру i в систему компоненты; Z_ji = inv(X_j) X_i.
    Невязка: [Log(R_Z^T R_pred)/sigma_R, (t_pred-t_Z)/sigma_t].
    Это отдельные ошибки вращения и переноса, не полный логарифм SE(3).
    Корень каждого остова закреплён как I; GT в оптимизацию не входит.
    """
    if translation_sigma <= 0 or rotation_sigma <= 0:
        raise ValueError("Positive residual scales required")
    model = integrate_pose_forest(ids, edges)
    variable = [i for i in sorted(ids) if i != model["nodes"][i]["component"]]
    initial = {i: np.array(n["T_component_camera"]) for i, n in model["nodes"].items()}
    measurements = [RelativePoseEdge.from_mapping(row) for row in edges]
    for measurement in measurements:
        measurement.require_metric()

    def unpack(x: np.ndarray) -> dict[str, np.ndarray]:
        poses = {i: m.copy() for i, m in initial.items()}
        for i, v in zip(variable, x.reshape(-1, 6)):
            poses[i][:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
            poses[i][:3, 3] = v[3:]
        return poses

    def residual(x: np.ndarray) -> np.ndarray:
        poses = unpack(x)
        values = []
        for edge in measurements:
            z = edge.T_second_first
            predicted = np.linalg.inv(poses[edge.second]) @ poses[edge.first]
            values.extend(
                Rotation.from_matrix(z[:3, :3].T @ predicted[:3, :3]).as_rotvec()
                / rotation_sigma
            )
            values.extend((predicted[:3, 3] - z[:3, 3]) / translation_sigma)
        return np.asarray(values)

    x0 = (
        np.concatenate(
            [
                np.r_[
                    Rotation.from_matrix(initial[i][:3, :3]).as_rotvec(),
                    initial[i][:3, 3],
                ]
                for i in variable
            ]
        )
        if variable
        else np.empty(0)
    )
    before = residual(x0)
    solution = (
        least_squares(residual, x0, loss="soft_l1", f_scale=1, max_nfev=100)
        if variable and edges
        else None
    )
    x = solution.x if solution is not None else x0
    for i, pose in unpack(x).items():
        model["nodes"][i]["T_component_camera"] = pose.tolist()
    model.update(
        optimization="scipy soft_l1 relative pose residual",
        initial_squared_residual=float(before @ before),
        final_squared_residual=float(residual(x) @ residual(x)),
        converged=bool(solution.success) if solution is not None else True,
        translation_sigma_m=translation_sigma,
        rotation_sigma_rad=rotation_sigma,
    )
    return model
