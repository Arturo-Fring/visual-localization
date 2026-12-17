"""Адаптеры измерений и общие пути. Эталонные позы здесь не читаются."""

import json
from pathlib import Path

import cv2
import numpy as np
from inputs import ROOT, Frames
from vision import features, lift

B = ROOT / "joint"
REPORT = Path("docs/lab_evidence/joint")
DUST = Path(".lab/dust2/original-extended/sensor")
SITES = ["apartment_0", "office", "chess", "1_room", "3_walking_xyz", "dust"]


def write(key, value):
    (REPORT / (key + ".json")).write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=1,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n"
    )


def folder(site):
    if site == "office2":
        site = "office"
    return ROOT / site / ("full" if site == "apartment_0" else "submaps")


class Sensor(Frames):
    def __init__(self, site, query=False):
        if site not in ("dust", "global_dust", "office2"):
            super().__init__(site, query)
            return
        self.site = site
        self.query = query
        self.tum = False
        self.stream = None
        if site in ("dust", "global_dust"):
            root = DUST if site == "dust" else DUST.parents[1] / "global-survey/sensor"
            self.base = root / ("query" if query else "reference")
            self.files = sorted(self.base.glob("*/rgb.png"))
            self.K = np.array(
                json.loads((root / "camera.json").read_text())["K"]
            ).reshape(3, 3)
            self.K[:2] *= 1.5
            self.K[:2, 2] += 0.25
        else:
            assert query
            self.base = B / "drives/office"
            self.files = sorted((self.base / "rgb").glob("*.png"))
            self.K = Frames("office").K
        expected = (
            112
            if site == "global_dust"
            else ({"dust": 73, "office2": 450}[site] if query else 70)
        )
        assert len(self.files) == expected

    def depth(self, i):
        if self.site not in ("dust", "global_dust") or self.query:
            return super().depth(i)
        z = np.load(self.files[i].parent / "depth_m.npy")
        return cv2.resize(
            np.nan_to_num(z, nan=0.0), (480, 360), interpolation=cv2.INTER_NEAREST
        )

    def survey(self, partial=False):
        if self.site in ("dust", "global_dust"):
            return list(range(len(self.files)))
        return super().survey(partial)

    def queries(self):
        if self.site in ("office2", "dust", "global_dust"):
            return list(range(len(self.files)))
        return super().queries()


def reference(f, i):
    p, d, _ = features(f, i, "xfeat")
    x = lift(p, f.depth(i), f.K)
    ok = (x[:, 2] > 0.25) & (x[:, 2] < 10)
    return x[ok], d[ok], p[ok]


def bank(f, ids):
    result = []
    for j, i in enumerate(ids):
        x, d, p = reference(f, i)
        result.append((j, False, p, d, x))
    return result
