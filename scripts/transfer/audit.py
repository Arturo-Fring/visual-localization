"""Декодированные изображения и разделение наборов, включая досъёмку и внешние виды."""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from workspace import KNOWN, ROOT, clips, sites


def digest(f):
    rgb = cv2.imread(str(f))
    assert rgb.shape == (360, 480, 3)
    return hashlib.sha256(rgb).digest()


def audit():
    cv2.setNumThreads(1)
    groups = {
        "survey": list((ROOT / "atlas").glob("*/rgb/*.png"))
        + list((ROOT / "boundary/rgb").glob("*.png"))
    }
    for ver in ("motion", "metric", "finite"):
        for s in KNOWN:
            groups["survey"].extend((ROOT / ver / "field" / s / "survey").glob("*.png"))
    for split in ("dev", "test", "stress", "frontier"):
        groups[split] = [
            ROOT / split / s / "rgb" / f"{i:05}.png"
            for clip in clips(split)
            for s, i in clip
        ]
        assert len(groups[split]) == sum(
            len(list((ROOT / split / s / "rgb").glob("*.png"))) for s in sites(split)
        )
    log = {}
    seen = set()
    with ThreadPoolExecutor(5) as pool:
        for name, paths in groups.items():
            hashes = list(pool.map(digest, sorted(paths)))
            unique = set(hashes)
            report = {
                "n": len(hashes),
                "unique": len(unique),
                "overlap": len(seen & unique),
                "sha256": hashlib.sha256(b"".join(hashes)).hexdigest(),
            }
            print(name, report, flush=True)
            log[name] = report
            assert not seen & unique
            if name != "survey":
                repeated = {h for h, n in Counter(hashes).items() if n > 1}
                bad = [
                    f
                    for f, h in zip(sorted(paths), hashes, strict=True)
                    if h in repeated
                ]
                # У выхода из скана Replica виден только фон рендера.
                for f in bad:
                    rgb = cv2.imread(str(f))
                    assert (
                        name == "test"
                        and f.parent.parent.name == "apartment_1"
                        and np.all(rgb == rgb[0, 0])
                    )
                report["flat_duplicates"] = [int(p.stem) for p in bad]
            seen.update(unique)
    (ROOT / "audit.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    audit()
