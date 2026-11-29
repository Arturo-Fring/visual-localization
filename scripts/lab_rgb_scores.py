#!/usr/bin/env python3
"""Cache RGB-only SIFT scores, with F/H geometric verification; no truth inputs."""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from uirs.research.lab import hash_file, write_json
from lab_match_views import sift_matches


def verified_score(first: tuple, second: tuple) -> int:
    p0, p1 = sift_matches(first, second)
    if len(p0) < 8:
        return 0
    cv2.setRNGSeed(42)
    _, hm = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0, maxIters=1000, confidence=0.99)
    _, fm = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 2.0, 0.99, 1000)
    return max(int(m.sum()) if m is not None else 0 for m in (hm, fm))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--queries", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = {
        "reference": hash_file(a.reference),
        "queries": hash_file(a.queries) if a.queries else None,
        "script": hash_file(Path(__file__)),
        "keypoints": 512,
        "ratio": 0.8,
        "ransac_pixels": 2,
        "seed": 42,
        "opencv": cv2.__version__,
    }
    state = a.output / "inputs.json"
    if state.exists() and json.loads(state.read_text()) != inputs:
        raise ValueError("Resume input signature changed")
    write_json(state, inputs)
    refs = json.loads(a.reference.read_text())
    queries = json.loads(a.queries.read_text()) if a.queries else refs
    cv2.setNumThreads(2)
    detector = cv2.SIFT_create(nfeatures=512)
    features = {}
    start = time.monotonic()
    for row in refs + queries:
        if row["id"] in features:
            continue
        image = Path(row["rgb"])
        if hash_file(image) != row["sha256"]:
            raise ValueError("RGB checksum failed")
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Unreadable image")
        features[row["id"]] = detector.detectAndCompute(gray, None)
    rows = []
    for i, q in enumerate(queries):
        saved = a.output / f"row-{i:04d}.npy"
        if saved.exists():
            score = np.load(saved, allow_pickle=False)
        else:
            score = np.array(
                [
                    0
                    if q["id"] == r["id"]
                    else verified_score(features[q["id"]], features[r["id"]])
                    for r in refs
                ],
                dtype=np.int32,
            )
            temporary = saved.with_suffix(".part")
            with temporary.open("wb") as f:
                np.save(f, score)
            temporary.replace(saved)
        if score.shape != (len(refs),):
            raise ValueError("Invalid saved score shape")
        rows.append(score)
        print(i + 1, len(queries), flush=True)
    np.savez(
        a.output / "scores.npz",
        scores=np.stack(rows),
        reference_ids=[r["id"] for r in refs],
        query_ids=[q["id"] for q in queries],
    )
    write_json(
        a.output / "summary.json",
        {
            "seconds": time.monotonic() - start,
            "reference": len(refs),
            "queries": len(queries),
            "depth_used": False,
            "poses_used": False,
        },
    )


if __name__ == "__main__":
    main()
