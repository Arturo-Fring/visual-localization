#!/usr/bin/env python3
"""Собрать проверенные съёмки ревизии в RGB-only индексы и отдельную оценку."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from uirs.research.lab import hash_file, write_json


def assemble(jobs: list[tuple[str, str]], output: Path) -> dict:
    """Проверить хеши, K, независимость сессий; не передавать query GT encoder."""
    output.mkdir(parents=True, exist_ok=True)
    labels, sessions, split_hashes = {}, {}, {}
    for role in ['reference', 'query']:
        frames, observations = [], []
        aggregate = output / (role+'-capture')
        (aggregate / 'evaluation').mkdir(parents=True, exist_ok=True)
        camera = None
        sessions[role] = []
        for job_role, job_id in jobs:
            if role != job_role:
                continue
            checkpoint = json.loads((ROOT/'.lab/queue'/job_id/'checkpoint.json').read_text())
            capture = Path(checkpoint['attempt'])/'capture'
            if checkpoint['status'] != 'passed':
                raise ValueError(f'Незавершённая съёмка {job_id}')
            state = json.loads((capture/'status.json').read_text())
            if state['status'] != 'passed':
                raise ValueError('Несогласованный статус съёмки')
            info = json.loads((capture/'camera.json').read_text())
            expected_c = [(info['width']-1)/2, (info['height']-1)/2]
            if not np.allclose([info['K'][2], info['K'][5]], expected_c):
                raise ValueError('Для нового банка нужна исправленная калибровка')
            if camera is not None and camera != info:
                raise ValueError('Камеры сессий различаются')
            camera = info
            sessions[role].append(str(capture))
            for row in json.loads((capture/'observations.json').read_text()):
                ident = f'{role}_{len(frames):05d}'
                rgb, depth = capture/row['rgb'], capture/row['depth']
                for path in [rgb, depth]:
                    if hash_file(path) != row['sha256'][path.name]:
                        raise ValueError('Повреждены исходные пиксели')
                if row['rgb_std'] <= 1 or row['valid_depth_fraction'] <= .1:
                    raise ValueError('Непригодный RGB-D кадр')
                frames.append({'id': ident, 'rgb': str(rgb), 'rgb_sha256': hash_file(rgb)})
                # Метка зафиксированной области из протокола, не вход encoder.
                place = 'p'+row['id'][1:4]
                labels[ident] = {'place': place, 'source_id': row['id'], 'capture': str(capture)}
                truth = json.loads((capture/'evaluation'/(row['id']+'.json')).read_text())
                truth['id'] = ident
                write_json(aggregate/'evaluation'/(ident+'.json'), truth)
                observations.append({**row, 'id': ident, 'rgb': str(rgb), 'depth': str(depth)})
        if not frames:
            raise ValueError('Пустой split')
        split_hashes[role] = {r['rgb_sha256'] for r in frames}
        write_json(output/(role+'.json'), {'frames': frames})
        write_json(aggregate/'camera.json', camera)
        write_json(aggregate/'observations.json', observations)
        write_json(aggregate/'status.json', {'status':'passed', 'derived_from': sessions[role]})
    duplicates = split_hashes['reference'] & split_hashes['query']
    if duplicates or set(sessions['reference']) & set(sessions['query']):
        raise ValueError('Reference/query имеют дубликаты или общую сессию')
    write_json(output/'evaluation/labels.json', labels)
    result = {'sessions': sessions, 'cross_split_rgb_duplicates': len(duplicates),
              'counts': {role: len(json.loads((output/(role+'.json')).read_text())['frames'])
                         for role in sessions}, 'query_GT_in_encoder_index': False}
    write_json(output/'audit.json', result)
    return result


def evaluate(dataset: Path, features: Path, output: Path) -> dict:
    """Оценить только заранее объявленные full и uniform-half варианты."""
    from uirs.evaluation.place_retrieval import reference_subset_report
    labels = json.loads((dataset/'evaluation/labels.json').read_text())
    ref = np.load(features/'reference.npy')
    query = np.load(features/'query.npy')
    ref_ids = json.loads((features/'reference.json').read_text())['ids']
    query_ids = json.loads((features/'query.json').read_text())['ids']
    for role, ids in [('reference', ref_ids), ('query', query_ids)]:
        index = json.loads((features/(role+'.json')).read_text())
        expected = json.loads((dataset/(role+'.json')).read_text())['frames']
        if (ids != [r['id'] for r in expected]
                or index['input_sha256'] != hash_file(dataset/(role+'.json'))
                or index['descriptors_sha256'] != hash_file(features/(role+'.npy'))):
            raise ValueError('Несогласованный индекс дескрипторов')
    result = {}
    for name, indices in [('full', list(range(len(ref)))), ('uniform_half', list(range(0, len(ref), 2)))]:
        result[name] = reference_subset_report(ref, [labels[i]['place'] for i in ref_ids],
                        query, [labels[i]['place'] for i in query_ids], query_ids, indices)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['assemble', 'evaluate'])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'assemble':
        protocol = json.loads(args.protocol.read_text())
        jobs = [(row['role'], row['job_id']) for row in protocol['configurations']]
        print(json.dumps(assemble(jobs, args.dataset), indent=2))
    else:
        print(json.dumps(evaluate(args.dataset, args.features, args.output), indent=2))
