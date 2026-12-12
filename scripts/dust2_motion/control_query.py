"""Замороженный локализатор Anchor с исходной картой для внешнего сравнения."""

import json

import cv2
import torch
from common import D, K
from locate import query
from locator import PlaceLocator

if __name__ == "__main__":
    cv2.setNumThreads(3)
    torch.set_num_threads(1)
    model = PlaceLocator()
    for split in ["fresh", "fresh_stress"]:
        results = []
        for path in query(split):
            pred = model.locate(
                cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), K
            )
            results.append(pred)
        (D / f"anchor_{split}.json").write_text(json.dumps(results))
