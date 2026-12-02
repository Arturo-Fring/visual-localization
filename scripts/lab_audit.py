#!/usr/bin/env python3
"""Проверить существующие материалы, сохранив компактные доказательства без изменения данных."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from uirs.research.lab import hash_file, write_json
from uirs.topology import TopologicalMap
from exp021_prepare_references import inspect_coverage
from exp022_survey_house import collect_survey


def command(argv: list[str]) -> dict:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return {'argv':argv,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'argv':argv,'error':str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path.home()/'workbench/visual-localization')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/lab_evidence/2026-11-29/inventory.json')
    args = parser.parse_args()
    source = args.source
    evidence = {'commands':[command(c) for c in [
        ['git','-C',str(source),'status','--short','--branch'],
        ['git','-C',str(source),'rev-parse','HEAD'],['df','-B1','-T'],['free','-b'],
        ['nvidia-smi'],['uv','--version'],['distrobox','list']]],
        'recordings':[], 'weights':[], 'environments':[], 'historical_metrics':{}}
    fingerprints = {}
    graph = TopologicalMap.from_file(ROOT/'examples/gazebo_room_v1/map.json')
    for session in sorted((source/'data/recordings').iterdir()):
        if not session.is_dir():
            continue
        record = {'id':session.name,'path':str(session)}
        frames_file = session/'derived/frames.csv'
        if frames_file.exists():
            with frames_file.open() as stream:
                rows = list(csv.DictReader(stream))
            files = [session/r['image_path'] for r in rows]
            hash_map = {row['image_path']:hash_file(path) for row,path in zip(rows,files) if path.is_file()}
            hashes = list(hash_map.values())
            fingerprints[session.name] = set(hashes)
            record.update(frame_count=len(rows),existing_images=len(hashes),
                          unique_image_hashes=len(set(hashes)), frames_csv_sha256=hash_file(frames_file))
            record['missing_images'] = [str(p) for p in files if not p.is_file()]
            write_json(ROOT/'.lab'/('frame-hashes-'+session.name+'.json'),hash_map)
        if session.name.startswith('house_'):
            record['survey'] = collect_survey(session)[0]
        elif frames_file.exists():
            record['coverage'] = inspect_coverage(session,graph)
        record['bag_sizes'] = {p.name:p.stat().st_size for p in session.glob('*.bag')}
        evidence['recordings'].append(record)
    evidence['cross_session_exact_duplicate_images'] = {
        a+' vs '+b:len(fingerprints[a]&fingerprints[b]) for a in fingerprints for b in fingerprints if a < b}
    roots = [Path.home()/'workbench/model-lab/weights',Path.home()/'.cache/torch',
             Path.home()/'.cache/huggingface',source/'third_party']
    for root in roots:
        if root.exists():
            for p in root.rglob('*'):
                if p.is_file() and (p.suffix in ('.pth','.pt','.ckpt','.safetensors') or 'blobs' in p.parts):
                    if p.stat().st_size > 1_000_000:
                        evidence['weights'].append({'path':str(p),'bytes':p.stat().st_size,'sha256':hash_file(p)})
    for env in [source/'.venv',Path.home()/'workbench/model-lab/map-anything/.venv',
                Path.home()/'workbench/model-lab/mast3r/.venv']:
        evidence['environments'].append({'path':str(env),'python':command([str(env/'bin/python'),'-V']),
            'shared_pth':[{'path':str(p),'content':p.read_text()} for p in env.glob('lib/python*/site-packages/uirs-shared.pth')]})
    for p in (source/'results').glob('exp02*/**/metrics.json'):
        evidence['historical_metrics'][str(p.relative_to(source))] = json.loads(p.read_text())
    write_json(args.output,evidence)
    print('Saved',args.output)


if __name__ == '__main__':
    main()
