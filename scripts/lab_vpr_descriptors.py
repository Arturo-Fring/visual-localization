#!/usr/bin/env python3
"""Извлечь VPR-дескрипторы с покадровыми checkpoints, привязанными к входам."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.methods.vpr import ResNetGeMEncoder
from uirs.research.lab import hash_file
from uirs.workflows.image_descriptors import encode_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", choices=["eigenplaces", "cosplace"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["reference", "validation", "query"],
                        help="Имена независимых сессий без фиксированной схемы старого набора")
    args = parser.parse_args()
    hub = Path.home() / ".cache/torch/hub"
    checkpoint = hub / "checkpoints" / f"ResNet18_512_{args.model}.pth"
    source = hub / f"gmberton_{args.model}_main" / f"{args.model}_model"
    encoder = ResNetGeMEncoder(checkpoint, source)
    identity = {
        **encoder.metadata,
        "adapter_sha256": hash_file(ROOT / "uirs/methods/vpr.py"),
        "method": args.model,
    }
    summary = encode_dataset(args.dataset, args.output, encoder, identity,
                             splits=args.splits)
    print(f"{args.model}: {summary['computed_descriptors']} computed, "
          f"{summary['reused_descriptors']} reused", flush=True)


if __name__ == "__main__":
    main()
