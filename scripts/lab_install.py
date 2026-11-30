#!/usr/bin/env python3
"""Install the locked CPU group without touching existing Python/ROS environments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import GB, disk_preflight, exclusive_lock, hash_file, run_job, write_json, storage_roots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'.lab')
    parser.add_argument('--python', default=str(Path.home()/'workbench/visual-localization/.venv/bin/python'))
    parser.add_argument('--execute', action='store_true', help='Default is dry-run')
    parser.add_argument('--group',choices=['cpu-geometry','test-tools','local-matching','scene-geometry'],default='cpu-geometry')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    external = storage_roots()
    reservation = (1 if args.group == 'test-tools' else 6)*GB
    capacity = disk_preflight(root, reservation, external)
    environment = root/'envs'/args.group
    wheels = root/'downloads'/args.group
    lock = ROOT/'configs/lab'/(args.group+'.lock')
    jobs = [
        ('create_environment', ['uv', 'venv', str(environment), '--python', args.python, '--seed']),
        ('downloaded', [str(environment/'bin/python'), '-m', 'pip', 'download',
                        '--only-binary=:all:', '--require-hashes', '--no-cache-dir',
                        '--index-url', 'https://pypi.org/simple', '--timeout', '60',
                        '--retries', '3', '--dest', str(wheels), '-r', str(lock)]),
        ('installed', [str(environment/'bin/python'), '-m', 'pip', 'install',
                       '--no-index', '--find-links', str(wheels), '--require-hashes',
                       '--no-cache-dir', '-r', str(lock)]),
        ('dependency_check', [str(environment/'bin/python'), '-m', 'pip', 'check']),
    ]
    if args.group == 'scene-geometry':
        # uv can synchronize this small environment even when it has no pip.
        # Wheels stay in the shared uv cache; the lock pins every artifact hash.
        jobs = [jobs[0],
                ('installed', ['uv', 'pip', 'sync', '--python', str(environment/'bin/python'),
                               '--require-hashes', '--index-url', 'https://pypi.org/simple', str(lock)]),
                ('dependency_check', ['uv', 'pip', 'check', '--python', str(environment/'bin/python')])]
    if args.group == 'local-matching':
        jobs[1][1].extend(['--extra-index-url','https://download.pytorch.org/whl/cpu'])
    print(json.dumps({'capacity':capacity, 'jobs': jobs, 'execute':args.execute}, indent=2))
    if not args.execute:
        return
    with exclusive_lock(root/'lab.lock'):
        suffix = '' if args.group == 'cpu-geometry' else '-'+args.group
        state_path = root/('install-cpu.json' if args.group == 'cpu-geometry' else 'install-'+args.group+'.json')
        state = json.loads(state_path.read_text()) if state_path.exists() else {'stages':[]}
        checksum = hash_file(lock)
        if state.get('requirements_sha256', checksum) != checksum:
            raise RuntimeError('Lock changed; use a fresh lab root/environment')
        state['requirements_sha256'] = checksum
        write_json(root/('capacity-before-install'+suffix+'.json'), capacity)
        wheels.mkdir(parents=True, exist_ok=True)
        (root/'tmp').mkdir(exist_ok=True)
        overrides = {'UV_CACHE_DIR': str(root/'cache/uv'), 'TMPDIR': str(root/'tmp'),
                     'PIP_CONFIG_FILE':'/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK':'1'}
        for stage, argv in jobs:
            if stage == 'create_environment' and (environment/'bin/python').exists():
                continue
            disk_preflight(root, reservation, external)
            attempt = root/'logs'/('install-'+args.group+'-'+stage+'-'+str(time.time_ns()))
            result = run_job(argv, attempt, timeout=1800, env=overrides,
                             capacity_root=root,external_roots=external)
            state['stages'].append({'stage':stage, 'status':result['status'], 'log':str(attempt)})
            state['status'] = stage if result['status'] == 'passed' else 'blocked'
            write_json(state_path, state)
            if result['status'] != 'passed':
                raise RuntimeError('Stage failed; resume same command. See ' + str(attempt))
        # Save exact wheel provenance, including dependencies. pip verified lock hashes.
        write_json(root/('wheel-inventory'+suffix+'.json'), [dict(file=p.name, bytes=p.stat().st_size,
                   sha256=hash_file(p)) for p in sorted(wheels.glob('*.whl'))])
        subprocess.run([str(environment/'bin/python'), str(ROOT/'scripts/lab_package_registry.py'),
                        '--output', str(root/('installed-packages'+suffix+'.json'))], check=True)
        print('Installed. Functional checks must pass before declaring smoke_passed.')


if __name__ == '__main__':
    main()
