"""Группировка RGB-D наблюдений в ограниченные локальные подкарты."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .rgbd_surfaces import RgbdView


@dataclass(frozen=True)
class LocalSubmap:
    """Именованная группа видов с центром в мировой системе, в метрах."""

    name: str
    center_world_m: np.ndarray
    views: tuple[RgbdView, ...]


def group_by_distance(views: list[RgbdView], radius_m: float,
                      max_views: int) -> list[LocalSubmap]:
    """Последовательно сгруппировать камеры по расстоянию до центра группы.

    Входные T_world_optical метрические. Каждая подкарта содержит не более
    `max_views` кадров в радиусе `radius_m` от первого центра; порядок входа
    определяет результат. Это организация данных, не оценка поз или слияние
    TSDF. Перекрывающиеся подкарты можно создавать отдельной стратегией.
    """
    if radius_m <= 0 or max_views < 1:
        raise ValueError("Positive radius and view budget required")
    pending = list(views)
    groups: list[LocalSubmap] = []
    while pending:
        anchor = pending.pop(0)
        center = anchor.T_world_optical[:3, 3].copy()
        chosen = [anchor]
        remaining = []
        for view in pending:
            distance = np.linalg.norm(view.T_world_optical[:3, 3] - center)
            if distance <= radius_m and len(chosen) < max_views:
                chosen.append(view)
            else:
                remaining.append(view)
        groups.append(LocalSubmap(f"submap_{len(groups):03d}", center, tuple(chosen)))
        pending = remaining
    return groups


def merge_submaps(submaps: list[LocalSubmap], name: str = "merged") -> LocalSubmap:
    """Объединить уникальные RGB-D виды метрических подкарт по имени.

    Совпадающие имена должны обозначать один и тот же кадр; конфликтующие
    позы или глубины запрещены. Результат объединяет наблюдения, но не
    оптимизирует позы и не выполняет TSDF fusion.
    """
    if not submaps:
        raise ValueError("Нужна хотя бы одна подкарта")
    unique: dict[str, RgbdView] = {}
    for submap in submaps:
        for view in submap.views:
            previous = unique.get(view.name)
            if previous is not None:
                if (not np.array_equal(previous.rgb, view.rgb)
                        or not np.array_equal(previous.depth_m, view.depth_m, equal_nan=True)
                        or not np.allclose(previous.K, view.K)
                        or not np.allclose(previous.T_world_optical, view.T_world_optical)):
                    raise ValueError(f"Конфликт наблюдения {view.name}")
            else:
                unique[view.name] = view
    centers = np.array([view.T_world_optical[:3, 3] for view in unique.values()])
    return LocalSubmap(name, centers.mean(axis=0), tuple(unique.values()))


def save_submaps(submaps: list[LocalSubmap], directory: "Path") -> None:
    """Сохранить RGB-D один раз на ID и манифест групп с SHA256 файлов.

    Пути к файлам основаны на хеше имени, поэтому имя кадра не может
    вывести запись за пределы каталога. NPZ хранит RGB uint8, оптическую
    Z-глубину в метрах, K в пикселях и T_world_optical в метрах.
    """
    import hashlib
    import json
    from pathlib import Path

    if not submaps:
        raise ValueError("Нужны подкарты")
    directory = Path(directory)
    views_dir = directory / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    merged = merge_submaps(submaps)
    records = {}
    for view in merged.views:
        filename = hashlib.sha256(view.name.encode()).hexdigest() + ".npz"
        path = views_dir / filename
        np.savez_compressed(path, rgb=view.rgb, depth_m=view.depth_m,
                            K=view.K, T_world_optical=view.T_world_optical)
        records[view.name] = {"file": f"views/{filename}",
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    groups = [{"name": item.name, "center_world_m": item.center_world_m.tolist(),
               "view_ids": [view.name for view in item.views]} for item in submaps]
    (directory / "manifest.json").write_text(json.dumps({"version": 1,
        "pose_convention": "T_world_optical, metres", "depth": "optical Z, metres",
        "views": records, "groups": groups}, ensure_ascii=False, indent=2) + "\n")


def load_submaps(directory: "Path") -> list[LocalSubmap]:
    """Проверить SHA256 и восстановить подкартные виды из NPZ-манифеста."""
    import hashlib
    import json
    from pathlib import Path

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != 1:
        raise ValueError("Неизвестная версия формата подкарт")
    views = {}
    for name, record in manifest["views"].items():
        path = directory / record["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"SHA256 не совпал для {name}")
        with np.load(path, allow_pickle=False) as data:
            views[name] = RgbdView(name, data["rgb"], data["depth_m"],
                                   data["K"], data["T_world_optical"])
    return [LocalSubmap(group["name"], np.asarray(group["center_world_m"], dtype=float),
                        tuple(views[name] for name in group["view_ids"]))
            for group in manifest["groups"]]
