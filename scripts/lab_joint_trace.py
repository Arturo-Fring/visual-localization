#!/usr/bin/env python3
"""Export arm/gripper joint configurations from a saved simulated sensor bag."""

import argparse
import json
from pathlib import Path
import rosbag

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bag", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
rows = []
with rosbag.Bag(str(args.bag)) as bag:
    for _, message, stamp in bag.read_messages(topics=["/joint_states"]):
        rows.append(
            {
                "stamp": stamp.to_sec(),
                "positions": {
                    name: value
                    for name, value in zip(message.name, message.position)
                    if name.startswith(("arm_", "gripper_"))
                },
            }
        )
args.output.write_text(json.dumps(rows) + "\n")
print("joint configurations", len(rows))
