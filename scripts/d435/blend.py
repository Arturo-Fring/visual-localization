"""Приоритет сильного согласия с тремя ближайшими. Слабая поправка при дальних опорах."""

from base import cv, np, read, save
from windows import root


def run():
    rows = []
    for a, b, c in zip(
        *(read(root / f"{k}.json") for k in ["rp_all_full", "rgbd", "multi"]),
        strict=True,
    ):
        assert a["i"] == b["i"] == c["i"] and a["seq"] == b["seq"] == c["seq"]
        if b["answer"]:
            b["tier"] = "near"
            rows.append(b)
            continue
        if c["answer"]:
            R = np.array(a["rotation"])
            d = cv.Rodrigues(np.array(c["rotation"]) @ R.T)[0]
            c["rotation"] = cv.Rodrigues(d * 0.5)[0] @ R
            c["answer"]["xyz"] = (
                np.array(a["answer"]["xyz"]) + c["answer"]["xyz"]
            ) * 0.5
            c["answer"]["yaw"] = np.arctan2(c["rotation"][2, 1], c["rotation"][2, 0])
            c["tier"] = "wide"
        rows.append(c)
    save(root / "blend.json", rows)


if __name__ == "__main__":
    run()
