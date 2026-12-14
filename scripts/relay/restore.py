"""Восстановление только отсутствующих весов time с проверкой опубликованных хешей."""

import hashlib
import json
from pathlib import Path

from visual import ROOT


def restore():
    manifest = json.loads(Path("docs/lab_evidence/relay/models.json").read_text())
    for name, digest in manifest["weights_sha256"].items():
        if name not in {f"both_time_{s}.pt" for s in (410, 411, 412)}:
            raise ValueError(name)
        data = (Path(__file__).parent / "weights" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(name)
        dest = ROOT / name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        if dest.read_bytes() != data:
            raise FileExistsError(f"{dest}: сохранена локальная версия")
        print(name, "OK")


if __name__ == "__main__":
    restore()
