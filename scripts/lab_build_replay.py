#!/usr/bin/env python3
"""Собрать автономный каталог RGB replay для карты Small House."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json
from uirs.workflows.replay_bundle import build_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".lab/replay/small-house")
    parser.add_argument("--goal", default="kitchen")
    parser.add_argument("--dataset", type=Path, help="Каталог с открытым query.json")
    parser.add_argument("--features", type=Path, help="Кэш EigenPlaces открытого query")
    parser.add_argument("--no-evaluation", action="store_true", help="Не читать разметку query")
    parser.add_argument("--occlusion-report", action="store_true",
                        help="Измерить чувствительность к закрытию нижней четверти RGB")
    parser.add_argument("--cosplace-features", type=Path,
                        help="Кэш CosPlace для тех же reference, validation и query")
    args = parser.parse_args()
    if (args.occlusion_report or args.cosplace_features) and args.no_evaluation:
        parser.error("Запрошенные сравнения требуют открытую evaluation-разметку")
    if bool(args.dataset) != bool(args.features):
        parser.error("--dataset и --features задаются вместе")
    bundle = build_bundle(ROOT, args.output, goal=args.goal, dataset=args.dataset,
                          features=args.features, evaluate=not args.no_evaluation)
    if args.cosplace_features:
        from uirs.workflows.replay_bundle import compare_cosplace
        report = compare_cosplace(ROOT, args.dataset, args.cosplace_features, bundle)
        write_json(args.output / "cosplace.json", report)
    if args.occlusion_report:
        from uirs.workflows.replay_bundle import occlusion_stress
        report = occlusion_stress(ROOT, args.output, bundle)
        write_json(args.output / "occlusion.json", report)
    print(f"{args.output / 'bundle.json'} · {len(bundle['frames'])} кадров")


if __name__ == "__main__":
    main()
