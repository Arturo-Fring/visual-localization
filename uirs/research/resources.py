"""Лёгкие проверки запаса памяти перед исследовательскими заданиями."""

from __future__ import annotations

from pathlib import Path


def require_memory_headroom(
    min_available_gib: float = 4.0,
    min_swap_free_gib: float = 1.0,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> tuple[float, float]:
    """Проверить `MemAvailable` и свободный swap до тяжёлых импортов.

    Значения возвращаются в ГиБ. `MemAvailable` учитывает вытесняемый
    файловый кэш; это защитный порог, а не прогноз пикового RSS процесса.
    При недостатке памяти исключение прекращает запуск до Open3D/PyTorch.
    """
    if min_available_gib < 0 or min_swap_free_gib < 0:
        raise ValueError("Memory thresholds must be nonnegative")
    values = {}
    for line in meminfo_path.read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip().split()[0]) / 1024**2
    available = values["MemAvailable"]
    swap_free = values["SwapFree"]
    if available < min_available_gib or swap_free < min_swap_free_gib:
        raise RuntimeError(
            f"Недостаточно памяти: доступно {available:.2f} ГиБ RAM и "
            f"{swap_free:.2f} ГиБ swap; требуется минимум "
            f"{min_available_gib:.1f} и {min_swap_free_gib:.1f} ГиБ."
        )
    return available, swap_free
