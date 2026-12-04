"""Проверка ранней остановки до загрузки тяжёлых библиотек."""

from pathlib import Path
import pytest

from uirs.research.resources import require_memory_headroom


def test_memory_headroom_accepts_sufficient_budget(tmp_path: Path) -> None:
    """При достаточном RAM и swap возвращаются значения в ГиБ."""
    path = tmp_path / "meminfo"
    path.write_text("MemAvailable: 6291456 kB\nSwapFree: 2097152 kB\n")
    assert require_memory_headroom(meminfo_path=path) == (6.0, 2.0)


def test_memory_headroom_stops_before_heavy_imports(tmp_path: Path) -> None:
    """Малый запас RAM или swap явно запрещает запуск."""
    path = tmp_path / "meminfo"
    path.write_text("MemAvailable: 524288 kB\nSwapFree: 524288 kB\n")
    with pytest.raises(RuntimeError, match="Недостаточно памяти"):
        require_memory_headroom(meminfo_path=path)
