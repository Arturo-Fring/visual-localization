#!/usr/bin/env python3
"""Подготовить ограниченный плотный банк и независимый query без чтения test."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.ndimage import distance_transform_edt
from uirs.research.lab import write_json, hash_file


def prepare(base_path: Path, mask_path: Path, output: Path, count: int = 24) -> dict:
    """Покрыть допустимые центры исходной маски, сохранив ограничения её полноты.

    Это известная GT-геометрия для подготовки съёмки, не восстановление поз.
    Маска — лишь поверхностный collision-скрининг; физические рёбра не создаются.
    Query смещён на 8 см и 0,12 рад, записывается отдельным запуском.
    Метки — фиксированные локальные области радиуса 0,2 м вокруг центров.
    """
    base = json.loads(base_path.read_text())
    with np.load(mask_path) as data:
        safe = data['rgbd_candidate'] & ~data['collision_inflated']
        resolution = float(data['resolution_m'])
        x0, y0 = data['origin_xy_cell']
    margin = distance_transform_edt(safe) * resolution
    cells = np.argwhere(safe & (margin >= .5))
    if len(cells) < count:
        raise ValueError('Недостаточно центров с запасом 0,5 м')
    chosen = [int(np.argmax(margin[cells[:, 0], cells[:, 1]]))]
    while len(chosen) < count:
        distance = np.linalg.norm(cells[:, None] - cells[chosen][None], axis=2).min(axis=1)
        distance[chosen] = -1
        # Области меток радиуса 0,2 м не должны пересекаться.
        if distance.max() * resolution < .5:
            break
        chosen.append(int(np.argmax(distance)))
    centres = [((x0 + cells[i, 1] + .5)*resolution,
                (y0 + cells[i, 0] + .5)*resolution) for i in chosen]
    reference, query = [], []
    for i, (x, y) in enumerate(centres):
        for h in range(8):
            reference.append({'id': f'p{i:03d}_h{h:02d}',
                              'pose': [float(x), float(y), 1.1, 0, .1, float(h*np.pi/4)]})
        for h in (1, 5):
            query.append({'id': f'q{i:03d}_h{h:02d}',
                          'pose': [float(x+.08), float(y), 1.15, 0, .1, float(h*np.pi/4+.12)]})
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    configurations = []
    for role, views in [('reference', reference), ('query', query)]:
        for batch, start in enumerate(range(0, len(views), 96)):
            config = copy.deepcopy(base)
            ident = f'revision-bookstore-{role}-{batch}'
            config.update(scene_id=ident, views=views[start:start+96], require_nonblank_rgbd=True)
            path = output / f'{role}-{batch}.json'
            write_json(path, config)
            configurations.append({'role': role, 'job_id': ident, 'config': str(path.resolve())})
            jobs.append({'id': ident, 'argv': ['bash', '{repo}/scripts/lab_simulation_host.sh',
                         '--house-camera', '--config', str(path.resolve()), '--execute', '--output', '{attempt}/capture'],
                         'inputs': [str(path.resolve()), str(mask_path.resolve()),
                                    '{repo}/scripts/lab_house_camera.py', '{repo}/scripts/lab_ros_entry.sh',
                                    '{repo}/scripts/lab_simulation_host.sh', config['world_path']],
                         'timeout_s': 480, 'reserve_bytes': 32212254720,
                         'min_available_ram_bytes': 3221225472})
    nearest = np.linalg.norm(np.argwhere(safe)[:, None] - cells[chosen][None], axis=2).min(axis=1)*resolution
    report = {'base_config': str(base_path.resolve()), 'mask': str(mask_path.resolve()),
              'mask_sha256': hash_file(mask_path), 'centres_xy_m': centres,
              'label_radius_m': .2, 'reference_views': len(reference), 'query_views': len(query),
              'angular_step_degrees': 45, 'horizontal_fov_degrees': float(np.degrees(base['horizontal_fov'])),
              'screened_centres': int(safe.sum()),
              'screened_centres_within_075m_fraction': float((nearest <= .75).mean()),
              'max_screened_distance_m': float(nearest.max()), 'configurations': configurations,
              'physical_traversal_verified': False,
              'coverage_scope': 'previously observed screened mask only, not whole room',
              'protocol': 'one fixed EigenPlaces model; full and uniform half references; no query tuning'}
    write_json(output / 'protocol.json', report)
    write_json(output / 'queue.json', {'jobs': jobs})
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('mask', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.base, a.mask, a.output), indent=2))
