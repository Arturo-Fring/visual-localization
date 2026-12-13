"""Возобновляемая загрузка диапазонов официального архива Replica для исследования."""

import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(".lab/transfer/raw")
OUT.mkdir(exist_ok=True, parents=True)
BASE = "https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0/replica_v1_0.tar.gz.parta"
SIZE = 50_000_000


def get(i):
    dest = OUT / f"{i:04d}"
    if dest.exists() and dest.stat().st_size == SIZE:
        return
    part, offset = divmod(i, 40)
    start = offset * SIZE
    tmp = dest.with_suffix(".tmp")
    for attempt in range(5):
        code = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "20",
                "--max-time",
                "180",
                "-r",
                f"{start}-{start + SIZE - 1}",
                BASE + chr(97 + part),
                "-o",
                str(tmp),
            ]
        )
        if not code and tmp.stat().st_size == SIZE:
            tmp.replace(dest)
            print(i, round(time.monotonic() - clock, 2), flush=True)
            return
        time.sleep(2**attempt)
    raise RuntimeError(i)


if __name__ == "__main__":
    clock = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(get, range(int(sys.argv[1]), int(sys.argv[2]))))
