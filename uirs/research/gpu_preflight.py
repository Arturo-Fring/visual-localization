"""Проверка ресурсов перед одиночным GPU inference тяжёлой модели."""

from __future__ import annotations


def require_cuda(min_ram_gib: float, min_vram_gib: float) -> dict[str, float | str]:
    """Проверить свободные RAM и VRAM без выделения крупных тензоров.

    Проверка не гарантирует, что модель поместится: промежуточные тензоры,
    фрагментация и параллельные процессы могут увеличить расход памяти.
    Каждый тяжёлый запуск дополнительно ограничивается timeout и выполняется
    отдельно. Возвращаемые объёмы приведены в GiB.
    """
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна в данном процессе")
    available_ram = psutil.virtual_memory().available / 1024**3
    try:
        free_vram, total_vram = torch.cuda.mem_get_info()
        device_name = torch.cuda.get_device_name(0)
    except RuntimeError as error:
        raise RuntimeError("CUDA видна библиотеке, но инициализация GPU недоступна") from error
    available_vram = free_vram / 1024**3
    if available_ram < min_ram_gib or available_vram < min_vram_gib:
        raise RuntimeError(
            f"Недостаточно памяти: RAM {available_ram:.2f}/{min_ram_gib:.2f} GiB, "
            f"VRAM {available_vram:.2f}/{min_vram_gib:.2f} GiB"
        )
    return {
        "device": device_name,
        "ram_available_gib": available_ram,
        "vram_free_gib": available_vram,
        "vram_total_gib": total_vram / 1024**3,
    }
