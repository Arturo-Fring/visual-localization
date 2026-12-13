"""Локальный редактор контуров. Правка задаёт допустимые центры платформы."""

import base64
import json
import sys
from pathlib import Path

import cv2
from floorplan import PALETTE, load
from room_data import bundle


def export(mode, site):
    a = load(mode, site)
    p = bundle(mode, site)
    picture = PALETTE[a["reason"]].transpose(1, 0, 2)[::-1, :, ::-1]
    ok, data = cv2.imencode(".png", picture)
    if not ok:
        raise OSError(p)
    template = Path(__file__).with_name("editor.html").read_text()
    out = p / "review.html"
    state = {
        "version": 1,
        "scene": site,
        "mode": mode,
        "signature": str(a["signature"]),
        "polygons": [],
    }
    out.write_text(
        template.replace("DATA_HERE", base64.b64encode(data).decode()).replace(
            "STATE_HERE", json.dumps(state)
        )
    )
    print(out.resolve())


if __name__ == "__main__":
    for name in sys.argv[1:]:
        export(*name.split("/"))
