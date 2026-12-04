"""Минимальная читающая диагностика CUDA без загрузки модели."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom


def command(*args: str) -> str:
    """Выполнить ограниченную по времени команду чтения состояния GPU."""
    return subprocess.run(args, text=True, capture_output=True, check=True,
                          timeout=5).stdout.strip()


def run() -> dict:
    """Создать тензор из 1024 float32, измерить VRAM и не менять систему."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    query = ("nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total",
             "--format=csv,noheader,nounits")
    before = command(*query)
    ram_before = command("free", "-b")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Выбранный Python не имеет доступного CUDA backend")
    device = torch.device("cuda:0")
    value = torch.arange(1024, dtype=torch.float32, device=device)
    checksum = float(value.sum().item())
    torch.cuda.synchronize()
    peak = int(torch.cuda.max_memory_allocated(device))
    after = command(*query)
    ram_after = command("free", "-b")
    del value
    return {"time": datetime.now().astimezone().isoformat(),
            "python": sys.executable, "torch": torch.__version__,
            "gpu_before": before, "gpu_after": after,
            "ram_before": ram_before, "ram_after": ram_after,
            "cuda_peak_allocated_bytes": peak, "checksum": checksum}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
