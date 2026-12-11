#!/usr/bin/env python3
"""Measure the effect of rotating reference cameras on the fixed Bookstore places."""

import argparse
import os
from pathlib import Path

import numpy as np
from lab_bookstore_vpr import DATA, OUT as VPR, ROOT, checked_descriptor_cache, mapping, read, sha, write_json
from uirs.methods.place_ranking import place_ranking, rank_places, reciprocal_rank_features
from uirs.workflows.image_descriptors import encode_dataset

OUT = DATA / 'viewpoint-control'
CAPTURES = ('capture-a', 'capture-b')
# Both large banks add two images within the same angular envelope as their small bank.
VIEWS = {'narrow2': (-20, 20), 'wide2': (-135, 135),
         'narrow4': (-20, -7, 7, 20), 'wide4': (-135, -45, 45, 135)}
BANKS = {'original': (), 'repeat1': (0,), **VIEWS}
MODELS = ('cosplace', 'eigenplaces')
SPLITS = ('dev', 'eval', 'graph')


def view_id(place, offset):
    return f'p{place:02}_{offset+180:03}'


def plan():
    from scipy.spatial.distance import cdist
    from scipy.spatial.transform import Rotation

    m = mapping()
    with np.load(DATA / 'survey/inputs.npz') as sensor:
        rig, k = sensor['body_from_optical'], sensor['k']
        width, height = map(int, sensor['shape'])
        stamps = sensor['stamps'][m['keyframes']]
    optical = np.load(DATA / 'survey/evaluation-only-poses.npy')[m['keyframes']]
    body = (optical @ np.linalg.inv(rig))[:, :2, 3]
    link_from_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    link_rotation = optical[:, :3, :3] @ link_from_optical.T
    rpy = Rotation.from_matrix(link_rotation).as_euler('xyz')
    member = np.asarray(m['camera_places'])
    offsets = sorted({0}.union(*VIEWS.values()))
    stations = []
    for place in np.unique(member):
        group = np.flatnonzero(member == place)
        distances = cdist(body[group], body[group])
        anchor = group[distances.mean(axis=1).argmin()]
        stations.append({'place': int(place), 'anchor_camera': int(anchor), 'stamp': int(stamps[anchor]),
                         'optical_xyz': optical[anchor, :3, 3].tolist(), 'rpy': rpy[anchor].tolist()})
    world = ROOT / '.lab/sources/worlds/aws-bookstore/worlds/bookstore.world'
    optics = dict(width=width, height=height, horizontal_fov=float(2 * np.arctan(width / (2 * k[0, 0]))),
                  near_m=.05, far_m=30., update_hz=10.)
    config = {'world_path': str(world), 'world_sha256': sha(world),
              'model_paths': [str(world.parents[1] / 'models')], 'resource_paths': [str(world.parents[1])],
              'minimum_world_models': 139, 'require_nonblank_rgbd': True, **optics}
    OUT.mkdir(exist_ok=True, parents=True)
    for name, group in zip(CAPTURES, (stations[::2], stations[1::2]), strict=True):
        views = []
        for station in group:
            roll, pitch, yaw = station['rpy']
            for offset in offsets:
                heading = (yaw + np.deg2rad(offset) + np.pi) % (2 * np.pi) - np.pi
                views.append({'id': view_id(station['place'], offset), 'pose': station['optical_xyz'] + [roll, pitch, heading]})
        write_json(OUT / f'{name}.json', {**config, 'scene_id': f'bookstore-rotation-{name}', 'views': views})
    write_json(OUT / 'plan.json', {
        'capture_sha256': {name: sha(OUT / f'{name}.json') for name in CAPTURES},
        'map_sha256': sha(DATA/'topology/map.json'),
        'reference_pose_sha256': sha(DATA/'survey/evaluation-only-poses.npy'),
        'stations': stations, 'optics': optics, 'yaw_zero_control': 0, 'extra_bank_offsets_deg': VIEWS,
    })


def index_captures():
    """Audit the achieved poses, and publish an RGB-only index for extraction."""
    from scipy.spatial.transform import Rotation

    from lab_bookstore_rank_vpr import known_inputs

    frozen = known_inputs()
    planned = read(OUT / 'plan.json')
    if frozen['map_sha256'] != planned['map_sha256']:
        raise ValueError('The capture plan refers to a different physical map')
    with np.load(DATA / 'survey/inputs.npz') as sensor:
        calibration = sensor['k']
    extra, actual_poses, runs = [], [], {}
    query_hashes = {r['rgb_sha256'] for split in SPLITS for r in read(VPR/'index'/f'{split}.json')['frames']}
    for name in CAPTURES:
        folder = OUT / name
        config = read(OUT / f'{name}.json')
        status = read(folder / 'status.json')
        if (status['status'] != 'passed' or read(folder/'config.json') != config
                or planned['capture_sha256'][name] != sha(OUT/f'{name}.json')):
            raise ValueError(f'Capture session {name} did not complete the frozen plan')
        camera = read(folder/'camera.json')
        optics = planned['optics']
        if ([camera['width'], camera['height']] != [optics['width'], optics['height']]
                or not np.allclose(np.array(camera['K']).reshape(3,3), calibration, atol=.01, rtol=0)):
            raise ValueError(f'Camera intrinsics differ from the original survey in {name}')
        rows = read(folder/'observations.json')
        if [r['id'] for r in rows] != [r['id'] for r in config['views']]:
            raise ValueError(f'Missing or out-of-order captures in {name}')
        for observation, requested in zip(rows, config['views'], strict=True):
            tag = observation['id']
            pose = read(folder/'evaluation'/f'{tag}.json')
            xyz, rpy = np.split(np.asarray(pose['actual_xyz_rpy']), 2)
            xyz_plan, rpy_plan = np.split(np.asarray(requested['pose']), 2)
            error_xyz = float(np.linalg.norm(xyz - xyz_plan))
            error_angle = float(np.rad2deg((Rotation.from_euler('xyz', rpy_plan).inv()
                                            * Rotation.from_euler('xyz', rpy)).magnitude()))
            rgb = folder / observation['rgb']
            digest = observation['sha256'][rgb.name]
            if error_xyz > .01 or error_angle > .5 or digest != sha(rgb) or digest in query_hashes:
                raise ValueError(f'Unexpected pose, RGB contents or split overlap in {tag}')
            extra.append({'id': tag, 'rgb': str(rgb), 'rgb_sha256': digest})
            actual_poses.append({'id': tag, 'place': int(tag[1:3]), 'offset_deg': int(tag[4:])-180,
                                 'optical_xyz': xyz.tolist(), 'yaw_rad': float(rpy[2]),
                                 'position_error_m': error_xyz, 'rotation_error_deg': error_angle,
                                 'rgb_std': observation['rgb_std'], 'near_depth_fraction': observation['near_depth_fraction']})
        runs[name] = {'observations_sha256': sha(folder/'observations.json'), 'views': len(rows),
                      'peak_sampled_rss_bytes': status['peak_sampled_container_rss_sum_bytes']}
    actual_by_id = {v['id']: v for v in actual_poses}
    expected = {view_id(s['place'], offset) for s in planned['stations'] for offset in {0}.union(*VIEWS.values())}
    if set(actual_by_id) != expected or len(extra) != len(expected):
        raise ValueError('Expected every planned yaw at each station exactly once')
    frames = [(v, actual_by_id[v['id']]) for v in sorted(extra, key=lambda a:a['id'])]
    write_json(OUT/'index/extra.json', {'frames': [r for r, _ in frames]})
    for split in SPLITS:
        write_json(OUT/'index'/f'{split}.json', read(VPR/'index'/f'{split}.json'))
    write_json(OUT/'actual.json', {'plan_sha256': sha(OUT/'plan.json'), 'extra_index_sha256': sha(OUT/'index/extra.json'),
                                   'runs': runs, 'views': [p for _, p in frames], 'prior_inputs': frozen})
    print('Audited new reference RGBs:', len(frames))


class CosPlace:
    def __init__(self):
        from lab_litevloc import REVISIONS, UPSTREAM, WORK, upstream_paths

        os.environ.setdefault('UIRS_LITEVLOC_COSPLACE_ONLY', '1')
        upstream_paths()
        from vpr_descriptor import CosPlaceExtractor

        self.extractor = CosPlaceExtractor(device='cpu')
        self.identity = {'device': 'cpu', 'model': 'cosplace', 'dimension': 256,
                         'weights_sha256': sha(WORK/'weights/ResNet18_256_cosplace.pth'),
                         'extractor_sha256': sha(UPSTREAM/'OpenNavMap/python/vpr_descriptor.py'),
                         'upstream_revisions': REVISIONS}

    def encode(self, images):
        return self.extractor.extract_batch([np.array(image) for image in images])


def extract(model):
    actual = read(OUT/'actual.json')
    if actual['extra_index_sha256'] != sha(OUT/'index/extra.json'):
        raise ValueError('Capture index has changed')
    if model == 'cosplace':
        encoder = CosPlace()
        identity = encoder.identity
        splits = ('extra', *SPLITS)
    else:
        import torch
        from lab_bookstore_vpr import load

        checked_descriptor_cache(model, ('reference', *SPLITS))
        previous = read(VPR/model/'model.json')
        encoder, identity = load(model, 'cuda')
        # The earlier adapter hash can predate additions unrelated to EigenPlaces.
        for key in ('model', 'source_sha256', 'weights_sha256', 'resize_hw', 'transform', 'torch'):
            if identity[key] != previous[key]:
                raise ValueError(f'New and cached {model} differ in {key}')
        identity['torch_cuda'] = torch.version.cuda
        splits = ('extra',)
    print(model, encode_dataset(OUT/'index', OUT/model, encoder, identity, splits=splits), flush=True)


def checked_features(root: Path, split: str, index: Path):
    record = read(root / f'{split}.json')
    descriptors = root / f'{split}.npy'
    if record['input_sha256'] != sha(index) or record['descriptors_sha256'] != sha(descriptors):
        raise ValueError(f'Stale descriptor cache: {root.name}/{split}')
    return np.load(descriptors)


def angles(truth_pose, cameras, gallery_places, query_places):
    """Diagnostic angle to references in the true place, within 0.6 camera metres."""
    from scipy.spatial.distance import cdist

    if len(truth_pose) != len(query_places):
        raise ValueError('Query diagnostic poses and label counts differ')
    query_yaw = np.arctan2(truth_pose[:,1,2], truth_pose[:,0,2])
    near = cdist(truth_pose[:,:2,3], cameras[:,:2]) <= .6
    eligible = near & (query_places[:,None] == gallery_places)
    yaw_delta = query_yaw[:,None] - cameras[:,2]
    degrees = np.rad2deg(np.abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))))
    return np.where(eligible, degrees, np.inf).min(axis=1)


def paired(original, variant, expected, mask, stamps):
    """Frame-level change with a paired, fixed 15-second block bootstrap."""
    before = original[mask, 0] == expected[mask]
    after = variant[mask, 0] == expected[mask]
    difference = after.astype(int) - before.astype(int)
    blocks = ((stamps[mask] - stamps[0]) // 15_000_000_000).astype(int)
    _, group = np.unique(blocks, return_inverse=True)
    count = np.bincount(group) if len(group) else np.array([], dtype=int)
    interval = None
    if len(count) >= 2:
        totals = np.bincount(group, weights=difference)
        sample = np.random.default_rng(42).integers(0, len(count), size=(4000, len(count)))
        estimates = totals[sample].sum(axis=1) / count[sample].sum(axis=1)
        interval = (np.percentile(estimates, [2.5, 97.5]) * 100).tolist()
    return {'frames': int(mask.sum()), 'repairs': int((difference == 1).sum()),
            'losses': int((difference == -1).sum()), 'top1_delta': int(difference.sum()),
            'blocks': len(count), 'block_bootstrap_95_pp': interval}


def diagnostic_margin(scores, target):
    true = scores[np.arange(len(target)), target]
    wrong = np.where(np.arange(scores.shape[1]) == target[:, None], -np.inf, scores).max(axis=1)
    return true, wrong


def evaluate():
    from lab_bookstore_rank_vpr import graph_distances, known_inputs, labels, metrics

    m = mapping()
    frozen = known_inputs()
    plan = read(OUT/'plan.json')
    actual = read(OUT/'actual.json')
    vpr_policy = read(VPR/'coverage-policy.json')['chosen']
    if (actual['prior_inputs'] != frozen or actual['plan_sha256'] != sha(OUT/'plan.json')
            or actual['extra_index_sha256'] != sha(OUT/'index/extra.json')
            or vpr_policy['partner'] != 'eigenplaces'):
        raise ValueError('The frozen inputs or previous fusion policy changed')
    extra = actual['views']
    membership = np.r_[m['camera_places'], [v['place'] for v in extra]]
    obstructed = {view['place'] for view in extra if view['near_depth_fraction'] >= .5}
    camera_ids = [str(i) for i in range(len(m['camera_places']))] + [e['id'] for e in extra]
    original = np.arange(len(m['camera_places']))
    bank_indices = {name: np.r_[original, np.flatnonzero(np.isin([v['offset_deg'] for v in extra], offsets)) + len(original)]
                    for name, offsets in BANKS.items()}
    captured = {e['id']: i for i, e in enumerate(extra)}
    reference = {
        'cosplace': np.loadtxt(DATA/'map/database_descriptors.txt', usecols=range(1,257)).astype(np.float32),
        'eigenplaces': np.load(VPR/'eigenplaces/reference.npy'),
    }
    checked_descriptor_cache('eigenplaces', ('reference', *SPLITS))
    with np.load(OUT.parent/'survey/inputs.npz') as sensor:
        if len(original) != len(reference['cosplace']) or len(sensor['stamps']) <= max(m['keyframes']):
            raise ValueError('CosPlace gallery no longer matches the original map')
    new = {name: checked_features(OUT/name, 'extra', OUT/'index/extra.json') for name in MODELS}
    control_anchor = [s['anchor_camera'] for s in plan['stations']]
    controls = [captured[view_id(s['place'], 0)] for s in plan['stations']]
    calibration = {name: np.sum(reference[name][control_anchor] * new[name][controls], axis=1).tolist() for name in MODELS}
    if plan['reference_pose_sha256'] != sha(DATA/'survey/evaluation-only-poses.npy'):
        raise ValueError('Survey pose audit changed after planning')
    reference_pose = np.load(DATA/'survey/evaluation-only-poses.npy')[m['keyframes']]
    reference_yaw = np.arctan2(reference_pose[:,1,2], reference_pose[:,0,2])
    captures_xy_yaw = [pose['optical_xyz'][:2]+[pose['yaw_rad']] for pose in extra]
    poses = np.vstack((np.column_stack((reference_pose[:,:2,3], reference_yaw)), captures_xy_yaw))
    summary = {'plan_sha256': sha(OUT/'plan.json'), 'actual_sha256': sha(OUT/'actual.json'),
               'fusion_weights_source_sha256': sha(VPR/'coverage-policy.json'),
               'same_yaw_cosine': calibration, 'model_identities': {name: read(OUT/name/'model.json') for name in MODELS},
               'banks': {name: {'count': len(ids), 'offsets_deg': BANKS[name],
                                'rgb_per_place': np.bincount(membership[ids]).tolist()} for name, ids in bank_indices.items()},
               'sensitivity_excluded_stations': sorted(obstructed), 'results': {}}
    comparisons = {'wide2_minus_narrow2': ('narrow2','wide2'), 'wide4_minus_narrow4': ('narrow4','wide4'),
                   'narrow4_minus_narrow2': ('narrow2','narrow4'), 'wide4_minus_wide2': ('wide2','wide4'),
                   'wide4_minus_original': ('original','wide4')}
    write_json(OUT/'banks.json', {name: [camera_ids[i] for i in ids] for name, ids in bank_indices.items()})
    distances = graph_distances(m)
    for phase in SPLITS:
        query = {name: checked_features(OUT/name if name == 'cosplace' else VPR/name, phase, VPR/'index'/f'{phase}.json')
                 for name in MODELS}
        similarities = {name: query[name] @ np.vstack((reference[name], new[name])).T for name in MODELS}
        with np.load(DATA/f'pairs-{phase}.npz') as prev:
            error = float(np.max(np.abs(prev['similarities'] - similarities['cosplace'][:, original])))
            if error > 1e-5:
                raise ValueError(f'{phase}: CosPlace pipeline differs from the original by {error}')
        truth = labels(phase)
        target = truth['place']
        known = truth['inside']
        masks = {'known': known, 'interior': truth['interior'], 'opposite_view': known & truth['reverse']}
        frames = read(VPR/'index'/f'{phase}.json')['frames']
        stamps = np.array([row['stamp'] for row in frames])
        truth_pose = np.load(DATA/phase/'evaluation-only-poses.npy')
        theta = {name: angles(truth_pose, poses[ids], membership[ids], target) for name, ids in bank_indices.items()}
        metrics_by_model, orders, clear_orders, reference_witness, margin_trace = {}, {}, {}, {}, {}
        view_coverage = {bank: {group: {'within_0.6m': int((mask & np.isfinite(a)).sum()),
                                      'also_within_45deg': int((mask & (a <= 45)).sum()),
                                      'median_yaw_error_deg_if_near': float(np.median(a[mask & np.isfinite(a)]))}
                                for group, mask in masks.items()} for bank, a in theta.items()}
        for name, ids in bank_indices.items():
            ranks, ref, clear_ranks = {}, {}, {}
            clear = ids[(ids < len(original)) | ~np.isin(membership[ids], list(obstructed))]
            for model in MODELS:
                ranks[model], placement = place_ranking(similarities[model][:, ids], membership[ids])
                ref[model] = ids[placement]
                clear_ranks[model], _ = place_ranking(similarities[model][:,clear], membership[clear])
            clear_ranks['fusion'] = reciprocal_rank_features([clear_ranks[model] for model in MODELS]) @ vpr_policy['weights']
            ranks['fusion'] = reciprocal_rank_features([ranks[model] for model in MODELS]) @ vpr_policy['weights']
            reference_witness[name] = ref
            for model, score in ranks.items():
                stat = metrics(score, truth, distances)
                top = rank_places(score)
                true_score, wrong_score = diagnostic_margin(score, target)
                margin_trace.setdefault(model, {})[name] = {
                    'mean_true': float(true_score[known].mean()), 'mean_best_wrong': float(wrong_score[known].mean()),
                    'mean_margin': float((true_score[known] - wrong_score[known]).mean())}
                orders.setdefault(model, {})[name] = top
                clear_orders.setdefault(model, {})[name] = rank_places(clear_ranks[model])
                stat['p04_as_p12'] = int((known & (target == 4) & (top[:,0] == 12)).sum())
                metrics_by_model.setdefault(model, {})[name] = stat
        effects = {model: {contrast: {group: paired(variants[a], variants[b], target, mask, stamps)
                                      for group, mask in masks.items()}
                           for contrast, (a, b) in comparisons.items()}
                   for model, variants in orders.items()}
        sensitivity = {model: {contrast: paired(variants[a], variants[b], target, known, stamps)
                               for contrast, (a, b) in comparisons.items()}
                       for model, variants in clear_orders.items()}
        summary['results'][phase] = {'metrics': metrics_by_model, 'paired_top1': effects, 'view_coverage': view_coverage,
                                     'scores': margin_trace, 'old_cosplace_error': error,
                                     'paired_top1_without_obstructed_stations': sensitivity}
        write_json(OUT/f'{phase}-frames.json', [
            {'stamp': int(stamp), 'place_evaluation_only': int(target[i]), 'reverse_evaluation_only': bool(truth['reverse'][i]),
             'rankings': {model: {bank: row[i,:5].tolist() for bank,row in variants.items()} for model,variants in orders.items()},
             'rgb_witness': {bank: {model: camera_ids[ref[i,orders['fusion'][bank][i,0]]] for model,ref in variants.items()}
                             for bank,variants in reference_witness.items()}}
            for i, stamp in enumerate(stamps)])
        print(phase, {model: {bank: vals['known']['top1'] for bank,vals in variants.items()}
                      for model,variants in metrics_by_model.items()}, flush=True)
    write_json(OUT/'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('plan', 'index', 'extract', 'evaluate'))
    parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    if args.stage == 'extract':
        if not args.model:
            parser.error('extract needs --model')
        extract(args.model)
    else:
        {'plan': plan, 'index': index_captures, 'evaluate': evaluate}[args.stage]()


if __name__ == '__main__':
    main()
