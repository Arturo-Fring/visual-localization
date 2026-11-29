#!/usr/bin/env python3
"""Register existing verified weight files by SHA256 without copying their bytes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uirs.research.lab import exclusive_lock, hash_file, write_json


def register_weights(records: list[dict], destination: Path) -> list[dict]:
    destination.mkdir(parents=True,exist_ok=True)
    registry = destination/'registry.json'
    prior = json.loads(registry.read_text()) if registry.exists() else []
    grouped = {row['sha256']:row for row in prior}
    # Verify all candidates before any alias mutation; a recorded hash is not
    # an independent publisher signature, only a local integrity identifier.
    for record in records:
        source = Path(record['path'])
        if source.stat().st_size != record['bytes'] or hash_file(source) != record['sha256']:
            raise ValueError('Weight changed since inventory: '+str(source))
    for record in records:
        source = Path(record['path'])
        checksum = record['sha256']
        if checksum not in grouped:
            alias = destination/(checksum+source.suffix)
            if alias.is_symlink() or alias.exists():
                if not alias.is_file() or hash_file(alias) != checksum:
                    raise ValueError('Refusing to overwrite conflicting weight alias: '+str(alias))
            else:
                alias.symlink_to(source.resolve())
            grouped[checksum] = {'sha256':checksum,'bytes':record['bytes'],
                                'central_path':str(source.resolve()),'alias':str(alias.absolute()),
                                'existing_paths':[],'status':'existing',
                                'integrity':'Local SHA256 verified; upstream publisher hash not independently verified'}
        row = grouped[checksum]
        alias = Path(row['alias'])
        if not alias.is_absolute(): alias = ROOT/alias
        if not alias.is_file() or hash_file(alias) != checksum:
            raise ValueError('Existing central alias is missing or changed: '+str(alias))
        if str(source) not in row['existing_paths']:
            row['existing_paths'].append(str(source))
    result = sorted(grouped.values(),key=lambda r:r['sha256'])
    write_json(registry,result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=ROOT/'.lab')
    args = parser.parse_args()
    root = args.root.resolve()
    with exclusive_lock(root/'lab.lock'):
        result = register_weights(json.loads(args.inventory.read_text())['weights'],root/'weights')
    print(json.dumps({'unique_payloads':len(result),'bytes':sum(r['bytes'] for r in result)}))


if __name__ == '__main__':
    main()
