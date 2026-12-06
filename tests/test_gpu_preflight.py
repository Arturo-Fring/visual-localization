"""Контракт предварительной CUDA-проверки при отсутствии устройства."""

import sys
import types

import pytest

from uirs.research.gpu_preflight import require_cuda


def test_cuda_unavailable(monkeypatch):
    """Недоступная CUDA останавливает запуск до загрузки весов."""
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="CUDA недоступна"):
        require_cuda(8, 6)


def test_cuda_initialization_failure(monkeypatch):
    """Видимость CUDA без доступа к устройству даёт понятную ошибку."""
    def fail():
        raise RuntimeError("driver denied")

    memory = types.SimpleNamespace(available=12 * 1024**3)
    cuda = types.SimpleNamespace(is_available=lambda: True, mem_get_info=fail)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(virtual_memory=lambda: memory))
    with pytest.raises(RuntimeError, match="инициализация GPU недоступна"):
        require_cuda(8, 6)


def test_insufficient_vram(monkeypatch):
    """Модель не загружается при недостаточном свободном объёме VRAM."""
    memory = types.SimpleNamespace(available=12 * 1024**3)
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda: (4 * 1024**3, 8 * 1024**3),
        get_device_name=lambda index: "test GPU",
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(virtual_memory=lambda: memory))
    with pytest.raises(RuntimeError, match="Недостаточно памяти"):
        require_cuda(8, 6)
