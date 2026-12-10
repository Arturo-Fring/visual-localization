#!/usr/bin/env python3
"""Последовательно выполнить задания argv с checkpoints попыток и resume успешных."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uirs.research.lab import disk_preflight, exclusive_lock, hash_file, run_job, write_json, storage_roots


def file_manifest(paths: list[Path]) -> dict[str, str]:
    """Хешировать явные входы либо каждый обычный файл во входном каталоге."""
    result = {}
    for path in paths:
        files = sorted(path.rglob('*')) if path.is_dir() else [path]
        for file in files:
            if file.is_dir() or '__pycache__' in file.parts or file.suffix == '.pyc':
                continue
            result[str(file)] = hash_file(file)
    return result


def outputs_intact(prior: dict) -> bool:
    manifest = prior.get('output_hashes')
    if not manifest:
        return False
    return all(Path(p).is_file() and hash_file(Path(p)) == checksum for p,checksum in manifest.items())


def run_queue(config: dict, root: Path, execute: bool) -> list[dict]:
    jobs = config['jobs']
    ids = [job['id'] for job in jobs]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',i) for i in ids):
        raise ValueError('Job IDs must be unique safe directory names')
    records = []
    for job in jobs:
        argv = [part.replace('{repo}',str(ROOT)).replace('{lab}',str(root)) for part in job['argv']]
        inputs = [Path(p.replace('{repo}',str(ROOT)).replace('{lab}',str(root)))
                  for p in job.get('inputs', [])]
        # Импортируемая библиотека тоже влияет на результат. Иначе изменение
        # FreeCamera/геометрии незаметно повторно использует старый passed.
        hashes = file_manifest(inputs + [ROOT/'scripts/lab_queue.py', ROOT/'uirs'])
        signature = hashlib.sha256(json.dumps([job,hashes],sort_keys=True).encode()).hexdigest()
        checkpoint = root/'queue'/job['id']/'checkpoint.json'
        prior = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        if prior.get('signature') == signature and prior.get('status') == 'passed' and outputs_intact(prior):
            records.append({'id':job['id'],'status':'already_passed'})
            continue
        if not execute:
            records.append({'id':job['id'],'argv':argv,'status':'planned'})
            continue
        external = storage_roots()
        capacity = disk_preflight(root, job.get('reserve_bytes',2_000_000_000),external)
        attempt = checkpoint.parent/('attempt-'+str(time.time_ns()))
        argv = [part.replace('{attempt}',str(attempt)) for part in argv]
        write_json(checkpoint, {'id':job['id'],'signature':signature,'status':'running','attempt':str(attempt)})
        env = {'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MPLCONFIGDIR':str(root/'cache/matplotlib')}
        env.update({k:v.replace('{repo}',str(ROOT)).replace('{lab}',str(root)) for k,v in job.get('env',{}).items()})
        write_json(attempt.parent/('inputs-'+attempt.name+'.json'),hashes)
        try:
            result = run_job(argv,attempt,job['timeout_s'],env=env,cwd=ROOT,
                             capacity_root=root,external_roots=external,
                             min_available_ram_bytes=job.get('min_available_ram_bytes', 0))
        except BaseException:
            if (attempt/'status.json').exists():
                result = json.loads((attempt/'status.json').read_text())
                result.update(id=job['id'],signature=signature,attempt=str(attempt))
                write_json(checkpoint,result)
            raise
        result['output_hashes'] = {}
        if result['status'] == 'passed':
            outputs = [Path(p.replace('{repo}', str(ROOT)).replace('{lab}', str(root))
                            .replace('{attempt}', str(attempt)))
                       for p in job.get('outputs', [])]
            try:
                result['output_hashes'] = file_manifest([attempt] + outputs)
            except OSError as exc:
                result.update(status='failed', error='Declared output missing: ' + str(exc))
        result.update(id=job['id'],signature=signature,attempt=str(attempt),capacity_before=capacity)
        write_json(checkpoint,result)
        records.append(result)
        if result['status'] != 'passed':
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue',type=Path)
    parser.add_argument('--root',type=Path,default=ROOT/'.lab')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    config = json.loads(args.queue.read_text())
    if args.execute:
        with exclusive_lock(root/'lab.lock'):
            result = run_queue(config,root,True)
    else:
        result = run_queue(config,root,False)
    print(json.dumps(result,indent=2))
    if any(r['status'] in ('failed','timeout','interrupted') for r in result):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
