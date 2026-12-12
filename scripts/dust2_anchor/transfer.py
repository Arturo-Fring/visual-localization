"""Диагностика смены рендерера на прежних кадрах Cycles."""

import json

import cv2
import numpy as np
from features import OUT, local
from learned import learned
from locator import Locator


def clean(rgb):
    # Убираем шум Монте-Карло и растягиваем локальный контраст.
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y = cv2.fastNlMeansDenoising(y, None, 16, 7, 17)
    y = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(y)
    return cv2.cvtColor(y, cv2.COLOR_GRAY2RGB)


def main():
    k = np.array(
        json.loads((OUT.parent / "global-survey/sensor/camera.json").read_text())["K"]
    ).reshape(3, 3)
    for tag in ["v2", "x2"]:
        loc = Locator("full", tag)
        outputs = []
        for path in sorted((OUT / "cross").glob("*.png")):
            img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            cv2.setRNGSeed(443)
            outputs.append(
                loc.predict(*(local if tag == "v2" else learned)(clean(img)), k)
            )
        (OUT / f"{tag}clean_full_cross.json").write_text(json.dumps(outputs))


if __name__ == "__main__":
    main()
