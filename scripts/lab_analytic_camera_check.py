#!/usr/bin/env python3
"""Проверить Gazebo RGB-D на аналитической комнате с известными плоскостями."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json


def prepare(output: Path) -> None:
    """Создать отдельный стенд, не меняя готовые исследовательские сцены."""
    output.mkdir(parents=True, exist_ok=True)
    boxes = [(3.1, 0, 1.5, .2, 8.4, 3.4), (-3.1, 0, 1.5, .2, 8.4, 3.4),
             (0, 4.1, 1.5, 6, .2, 3.4), (0, -4.1, 1.5, 6, .2, 3.4),
             (0, 0, -.1, 6, 8, .2), (0, 0, 3.1, 6, 8, .2)]
    models = []
    for i, (x, y, z, a, b, c) in enumerate(boxes):
        geometry = f'<geometry><box><size>{a} {b} {c}</size></box></geometry>'
        models.append(f'<model name="wall{i}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose>'
                      f'<link name="wall"><collision name="c">{geometry}</collision>'
                      f'<visual name="v">{geometry}</visual></link></model>')
    world = output / 'analytic.world'
    world.write_text('<sdf version="1.6"><world name="default"><scene><ambient>1 1 1 1</ambient>'
                     '</scene>' + ''.join(models) + '</world></sdf>')
    poses = [[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 1.5707963267948966],
             [0, 0, 1, 0, 0, 3.141592653589793], [.4, -.7, 1.3, .2, .3, -.5]]
    config = {'scene_id': 'analytic_geometry_revision', 'world_path': str(world.resolve()),
              'world_sha256': hash_file(world), 'model_paths': [], 'resource_paths': [],
              'minimum_world_models': 6, 'width': 320, 'height': 240,
              'horizontal_fov': 1.2217304764,
              'views': [{'id': f'pose{i}', 'pose': pose} for i, pose in enumerate(poses)]}
    path = output / 'scene.json'
    write_json(path, config)
    queue = {'jobs': [{'id': 'revision-analytic-camera',
                      'argv': ['bash', '{repo}/scripts/lab_simulation_host.sh', '--house-camera',
                               '--config', str(path.resolve()), '--execute', '--output', '{attempt}/capture'],
                      'inputs': [str(path.resolve()), str(world.resolve()),
                                 '{repo}/uirs/research/free_camera.py', '{repo}/scripts/lab_house_camera.py'],
                      'timeout_s': 300, 'reserve_bytes': 32212254720,
                      'min_available_ram_bytes': 3221225472}]}
    write_json(output / 'queue.json', queue)


def verify(capture: Path, output: Path) -> dict:
    """Сопоставить Z-depth с пересечением луча и шести известных стен."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    camera = json.loads((capture / 'camera.json').read_text())
    k = np.array(camera['K']).reshape(3, 3)
    rows = []
    for item in json.loads((capture / 'observations.json').read_text()):
        truth = json.loads((capture / 'evaluation' / (item['id'] + '.json')).read_text())
        pose = np.asarray(truth['actual_xyz_rpy'])
        requested = np.asarray(truth['requested_xyz_rpy'])
        depth = np.load(capture / item['depth'])
        v, u = np.mgrid[4:depth.shape[0]-4:4, 4:depth.shape[1]-4:4]
        # Независимый расчёт: optical (x,y,z) -> link (z,-x,-y).
        optical = np.stack([(u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)], axis=-1)
        link = np.stack([optical[..., 2], -optical[..., 0], -optical[..., 1]], axis=-1)
        rays = link @ Rotation.from_euler('xyz', pose[3:]).as_matrix().T
        hits = []
        for axis, bounds in enumerate([(-3., 3.), (-4., 4.), (0., 3.)]):
            for boundary in bounds:
                with np.errstate(divide='ignore', invalid='ignore'):
                    t = (boundary-pose[axis])/rays[..., axis]
                hits.append(np.where(t > 0, t, np.inf))
        expected = np.min(hits, axis=0)
        observed = depth[v, u]
        error = np.abs(observed-expected)
        rotation_error = (Rotation.from_euler('xyz', pose[3:]).inv() *
                          Rotation.from_euler('xyz', requested[3:])).magnitude()
        rows.append({'id': item['id'], 'samples': int(error.size),
                     'finite_fraction': float(np.isfinite(observed).mean()),
                     'median_absolute_z_error_m': float(np.median(error)),
                     'max_absolute_z_error_m': float(error.max()),
                     'position_error_m': float(np.linalg.norm(pose[:3]-requested[:3])),
                     'rotation_error_rad': float(rotation_error)})
    result = {'capture': str(capture.resolve()), 'camera': camera, 'views': rows,
              'passed': all(r['finite_fraction'] == 1 and r['max_absolute_z_error_m'] < .02
                            and r['position_error_m'] < 1e-4 and r['rotation_error_rad'] < .003
                            for r in rows)}
    write_json(output, result)
    if not result['passed']:
        raise ValueError('Analytic depth/pose check failed; inspect saved errors')
    return result


def main() -> None:
    """Подготовить стенд либо проверить завершённую съёмку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.path)
    else:
        print(json.dumps(verify(args.path, args.output), indent=2))


if __name__ == '__main__':
    main()
