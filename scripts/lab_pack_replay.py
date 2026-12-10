#!/usr/bin/env python3
"""Упаковать измеренный replay для просмотра без моделей и окружения ROS."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene-license", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.bundle / "bundle.json").read_text())
    rows = data["references"] + data["frames"]
    rows += [candidate for frame in data["frames"] for candidate in frame["candidates"]]
    paths = {}
    for row in rows:
        old = row["rgb"]
        row["rgb"] = Path(old).with_suffix(".jpg").as_posix()
        paths[old] = row["rgb"]
    data["provenance"]["display_rgb"] = "JPEG quality 82; descriptors and diagnostics use original PNG"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=6) as out:
        for old, new in sorted(paths.items()):
            with Image.open(args.bundle / old) as img:
                buffer = io.BytesIO()
                img.convert("RGB").save(buffer, "JPEG", quality=82)
            out.writestr(new, buffer.getvalue())
        out.writestr("bundle.json", json.dumps(data, ensure_ascii=False, allow_nan=False))
        out.write(args.bundle / "diagnostics.json", "diagnostics.json")
        for name in ("cosplace.json", "occlusion.json"):
            file = args.bundle / name
            if file.is_file():
                out.write(file, name)
        out.write(args.scene_license, "LICENSE-AWS-SMALL-HOUSE.txt")


if __name__ == "__main__":
    main()
