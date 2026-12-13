"""Последовательная распаковка выбранных квартир без извлечения внешних ссылок."""

import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

root = Path(".lab/transfer")


class Parts:
    def __init__(self):
        self.idx = 0
        self.f = None

    def read(self, n):
        if self.f:
            result = self.f.read(n)
            if result:
                return result
            self.f.close()
        file = root / "raw" / f"{self.idx:04}"
        print(file, flush=True)
        for _ in range(600):
            if file.exists():
                break
            time.sleep(2)
        self.idx += 1
        self.f = file.open("rb")
        return self.read(n)


if __name__ == "__main__":
    selected = set(sys.argv[1:])
    last = None
    with tarfile.open(fileobj=Parts(), mode="r|gz", bufsize=1 << 20) as tar:
        for entry in tar:
            first = entry.name.split("/")[0]
            if last != first:
                selected.discard(last)
                if not selected:
                    break
                print("scene", first, flush=True)
                last = first
            if first not in selected or not entry.isfile():
                continue
            if not re.fullmatch(r"[\w./-]+", entry.name) or ".." in entry.name:
                raise ValueError(entry.name)
            out = root / entry.name
            out.parent.mkdir(exist_ok=True, parents=True)
            print(entry.name, entry.size, flush=True)
            if out.exists() and out.stat().st_size == entry.size:
                continue
            tmp = out.with_suffix(".partial")
            with tmp.open("wb") as f:
                shutil.copyfileobj(tar.extractfile(entry), f, 1 << 20)
            assert tmp.stat().st_size == entry.size
            tmp.replace(out)
