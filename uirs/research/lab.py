"""Linux-утилиты для ограниченных и возобновляемых исследовательских заданий."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Iterator

GB = 1_000_000_000


def available_ram_bytes() -> int:
    """Прочитать MemAvailable Linux: оценку доступной без вытеснения памяти."""
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable missing from /proc/meminfo')


def storage_roots() -> list[Path]:
    """Учитывать также общее хранилище кода, кэшей и контейнеров."""
    home = Path.home()
    return [home/p for p in ('workbench','youbot_sim_ws','.cache/torch',
            '.cache/huggingface','.cache/uv',
            '.local/share/uv/python')]


def write_json(path: Path, value: object) -> None:
    """Атомарно записать JSON: после прерывания остаётся предыдущая целая версия."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and hash_file(path) == expected_sha256


def check_capacity(target_free: int, system_free: int, used: int,
                   additional: int, budget: int = 400 * GB,
                   reserve: int = 30 * GB) -> None:
    """Консервативно зарезервировать место под загрузку, распаковку и результат."""
    if min(target_free, system_free, used, additional, budget, reserve) < 0:
        raise ValueError('Capacity values must be nonnegative')
    if min(target_free, system_free) - additional < reserve:
        raise RuntimeError('Insufficient space to retain the 30 GB reserve')
    if used + additional > budget:
        raise RuntimeError('Research storage would exceed the 400 GB budget')


def disk_preflight(root: Path, additional: int, external: list[Path] | None = None) -> dict:
    roots = [root, *(external or [])]
    existing = [str(p) for p in roots if p.exists()]
    # Один вызов du учитывает hard links один раз и не следует symlinks.
    output = subprocess.check_output(['du', '-sc', '-B1', *existing], text=True)
    used = int(output.splitlines()[-1].split()[0])
    target_free = shutil.disk_usage(root).free
    system = shutil.disk_usage('/')
    system_free = system.free
    # Слои rootless-контейнера могут быть недоступны host du. Учитываем занятое
    # место всего раздела и все исследовательские корни, включая другие FS.
    # Это консервативный двойной учёт данных на /, зато не пропускает кэш
    # на внешнем разделе или недоступные слои контейнера.
    charged = used + system.used
    check_capacity(target_free, system_free, charged, additional)
    return dict(used_bytes=used, charged_budget_bytes=charged, system_used_bytes=system.used, target_free_bytes=target_free,
                system_free_bytes=system_free, reserved_additional_bytes=additional,
                budget_bytes=400*GB, reserve_bytes=30*GB, accounted_roots=existing)


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Ядро снимает блокировку при сбое; inode файла блокировки не удаляется."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another laboratory job holds ' + str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def stop_group(proc: subprocess.Popen, grace: float = 10) -> None:
    """Остановить только группу процессов этого задания, включая дочерние."""
    for sig, wait in [(signal.SIGINT, grace), (signal.SIGTERM, 3), (signal.SIGKILL, 1)]:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
        # Родитель мог завершиться раньше дочерних процессов.
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(min(wait, 0.2))
    if proc.poll() is None:
        proc.wait()


def resource_sample(pgid: int) -> dict:
    """Суммировать RSS группы; общие страницы могут учитываться дважды."""
    sample = {'monotonic_s': time.monotonic(), 'group_rss_bytes': 0,
              'device_vram_used_mib': None}
    try:
        rows = subprocess.check_output(['ps', '-eo', 'pgid=,rss='], text=True, timeout=2)
        sample['group_rss_bytes'] = sum(int(r.split()[1])*1024 for r in rows.splitlines()
                                        if int(r.split()[0]) == pgid)
    except (OSError, subprocess.SubprocessError):
        sample['group_rss_bytes'] = None
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'],
                                     stderr=subprocess.DEVNULL, text=True, timeout=2)
        sample['device_vram_used_mib'] = sum(int(v) for v in gpu.splitlines())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return sample


def rss_for_environment(key: str, value: str) -> dict:
    """Суммировать RSS процессов с точным маркером окружения запуска."""
    marker=(key+'='+value).encode()
    residents=0
    processes=0
    for path in Path('/proc').iterdir():
        if not path.name.isdigit(): continue
        try:
            if marker not in (path/'environ').read_bytes().split(b'\0'): continue
            for line in (path/'status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    residents+=int(line.split()[1])*1024
                    processes+=1
        except OSError: pass
    return {'wall_monotonic_s':time.monotonic(),'marked_processes':processes,'rss_sum_bytes':residents}


def run_job(argv: list[str], output: Path, timeout: float,
            env: dict[str, str] | None = None, cwd: Path | None = None,
            capacity_root: Path | None = None, external_roots: list[Path] | None = None,
            min_available_ram_bytes: int = 0) -> dict:
    """Запустить одно дерево процессов и сохранить лог, ресурсы и checkpoint."""
    if not argv or timeout <= 0 or min_available_ram_bytes < 0:
        raise ValueError('An argv and positive wall timeout are required')
    if min_available_ram_bytes and available_ram_bytes() < min_available_ram_bytes:
        raise RuntimeError('Insufficient available RAM before job')
    output.mkdir(parents=True, exist_ok=False)
    status = {'argv': argv, 'status': 'running', 'returncode': None,
              'started_unix_s': time.time(), 'cwd': str(cwd or Path.cwd()),
              'environment_overrides': env or {}}
    write_json(output/'status.json', status)
    started = time.monotonic()
    samples = []
    proc = None
    timed_out = False
    previous_term = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise KeyboardInterrupt('Job supervisor received SIGTERM')

    signal.signal(signal.SIGTERM, terminate)
    next_capacity_check = 0.0
    try:
        with (output/'stdout.log').open('wb') as log:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=cwd, env={**os.environ, **(env or {})},
                                    start_new_session=True)
            while proc.poll() is None:
                if time.monotonic() - started >= timeout:
                    timed_out = True
                    break
                if shutil.disk_usage('/').free < 30*GB:
                    raise RuntimeError('System reserve reached during job')
                if min_available_ram_bytes and available_ram_bytes() < min_available_ram_bytes:
                    raise RuntimeError('Available RAM reserve reached during job')
                if capacity_root is not None and shutil.disk_usage(output).free < GB:
                    raise RuntimeError('Output filesystem reserve reached during job')
                if capacity_root is not None and time.monotonic() >= next_capacity_check:
                    status['capacity_latest'] = disk_preflight(capacity_root, 0, external_roots)
                    next_capacity_check = time.monotonic() + 10
                samples.append(resource_sample(proc.pid))
                write_json(output/'resources.json', samples)
                time.sleep(min(0.5, timeout/4))
            if timed_out:
                stop_group(proc)
            status['returncode'] = proc.wait()
            status['status'] = 'timeout' if timed_out else ('passed' if proc.returncode == 0 else 'failed')
            if capacity_root is not None:
                status['capacity_after'] = disk_preflight(capacity_root, 0, external_roots)
    except BaseException as exc:
        status['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        status['error'] = repr(exc)
        raise
    finally:
        # Повторный сигнал не должен прервать cleanup и преждевременно снять lock.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if proc is not None:
            stop_group(proc)
        status['elapsed_wall_s'] = time.monotonic() - started
        status['finished_unix_s'] = time.time()
        status['peak_sampled_group_rss_bytes'] = max((s['group_rss_bytes'] or 0 for s in samples), default=0)
        status['peak_sampled_device_vram_mib'] = max((s['device_vram_used_mib'] or 0 for s in samples), default=0)
        status['gpu_sampling_available'] = any(s['device_vram_used_mib'] is not None for s in samples)
        write_json(output/'status.json', status)
        signal.signal(signal.SIGTERM, previous_term)
    return status
