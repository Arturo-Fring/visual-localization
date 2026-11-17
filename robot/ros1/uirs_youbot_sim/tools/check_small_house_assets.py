#!/usr/bin/env python3
"""Offline verification of AWS RoboMaker Small House asset layout.

Does not need ROS, Gazebo, PyTorch or network access; no changes to upstream.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def inspect_assets(root: Path) -> dict:
    world_path = root / "worlds" / "small_house.world"
    if not world_path.is_file():
        raise ValueError("Missing upstream world: " + str(world_path))
    xml = ET.parse(world_path).getroot()
    models = xml.findall("./world/model")
    if len(models) < 30:
        raise ValueError("Unexpectedly small or malformed Small House world")
    uris = {
        (tag.text or "").strip()
        for tag in xml.findall(".//uri")
        if (tag.text or "").strip().startswith("model://")
    }
    missing = []
    for uri in sorted(uris):
        name = uri[len("model://"):].split("/")[0]
        if not ((root / "models" / name / "model.sdf").is_file()
                and (root / "models" / name / "model.config").is_file()):
            missing.append(name)
    if missing:
        raise ValueError("Missing local Gazebo models: " + ", ".join(missing))
    model_count = len(uris)
    if model_count < 30:
        raise ValueError("Too few referenced local models; expected furnished house")
    return {
        "world": str(world_path),
        "placed_models": len(models),
        "distinct_local_models": model_count,
        "all_referenced_model_descriptions_found": True,
        "note": "Checks file presence and SDF model index, not rendering, collisions or a safe youBot spawn.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_assets(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
