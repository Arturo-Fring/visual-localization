#!/usr/bin/env python3
"""Freeze a place graph and evaluate bounded, causal hypothesis consensus in Bookstore."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations, product
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist

from lab_litevloc import ROOT, read, sha

sys.path.insert(0, str(ROOT))
from uirs.methods.place_consensus import Hypothesis, Limits, RouteBudget, consistency, current_support, planar, project_places
from uirs.methods.sequence_inference import filter_sequence
from uirs.research.lab import write_json
from uirs.workflows.sequence_localization import node_scores

DATA = ROOT / '.lab/bookstore-drive'
OUT = DATA / 'topology'
N_CANDIDATES = 5
PLACE_DIAMETER = 1.15
REVISIT_RADIUS = .55
SUPPORT_RADIUS = 1.15
BOUNDARY_MARGIN = .25


def edges(layer):
    return [(int(a), int(b), float(w)) for a, b, w in
            (line.split() for line in (DATA / f'map/edges_{layer}.txt').read_text().splitlines())]


def make_map():
    with np.load(DATA / 'map-poses.npz') as data, np.load(DATA / 'survey/inputs.npz') as survey:
        indices = data['keyframes']
        rig = survey['body_from_optical']
        stamps = survey['stamps'][indices]
        surveyed = data['poses']
    optical = surveyed[indices]
    surveyed_xy = (surveyed @ np.linalg.inv(rig))[:, :2, 3]
    xy = surveyed_xy[indices]
    labels = fcluster(linkage(pdist(xy), method='complete'), PLACE_DIAMETER, criterion='distance')
    ids = {int(p): i for i, p in enumerate(dict.fromkeys(labels))}
    labels = np.array([ids[int(p)] for p in labels])
    groups = [np.flatnonzero(labels == p) for p in ids.values()]
    centers = np.array([xy[g].mean(axis=0) for g in groups])
    # Use measured planar arc lengths, consistent with the positions used by the Euclidean control.
    distance_surveyed = np.r_[0., np.linalg.norm(np.diff(surveyed_xy, axis=0), axis=1).cumsum()]
    traversals = [(a, b, float(abs(distance_surveyed[indices[b]] - distance_surveyed[indices[a]])))
                  for a, b, _ in edges('trav')]
    covis = edges('covis')
    # Distinct temporal visits must agree locally. Co-visibility alone creates no motion edge.
    revisits = [(a, b, float(np.linalg.norm(xy[a] - xy[b]))) for a, b in combinations(range(len(xy)), 2)
                if (stamps[b] - stamps[a] >= 12e9 and labels[a] == labels[b]
                    and np.linalg.norm(xy[a] - xy[b]) <= REVISIT_RADIUS)]
    lengths = np.zeros((len(xy), len(xy)))
    for a, b, length in traversals + revisits:
        lengths[a, b] = lengths[b, a] = max(length, 1e-4)
    paths = shortest_path(lengths, directed=False)
    if np.any(paths + 1e-8 < cdist(xy, xy)):
        raise ValueError('Route length cannot be shorter than a straight line in the same map')
    place_traversals = sorted({tuple(sorted((int(labels[a]), int(labels[b])))) for a, b, _ in traversals
                              if labels[a] != labels[b]})
    place_covis = sorted({tuple(sorted((int(labels[a]), int(labels[b])))) for a, b, _ in covis
                         if labels[a] != labels[b]})
    weights = np.loadtxt(DATA / 'map/database_descriptors.txt', usecols=range(1, 257))
    sims = weights @ weights.T
    # Mutual retrieval across nonadjacent places marks visual ambiguity, not movement.
    remote = (paths >= 2.) & (labels[:, None] != labels[None, :])
    rank = np.argsort(-np.where(remote, sims, -np.inf), axis=1, kind='stable')[:, :3]
    alias = [(a, int(b), float(sims[a, b])) for a in range(len(xy)) for b in rank[a]
             if a < b and remote[a, b] and sims[a, b] >= .75 and a in rank[b]]
    maps = {'camera_places': labels.tolist(), 'camera_xy': xy.tolist(), 'centers': centers.tolist(),
            'keyframes': indices.tolist(), 'camera_traversals': traversals, 'camera_covis': covis,
            'revisit_links': revisits, 'place_traversals': place_traversals, 'place_covis': place_covis,
            'visual_alias': alias, 'place_alias': sorted({tuple(sorted((int(labels[a]), int(labels[b]))))
                                                        for a, b, _ in alias})}
    return maps, optical, rig, paths


def load_observations(phase, mapping, optical, rig, *, support_radius=SUPPORT_RADIUS):
    with np.load(DATA / phase / 'inputs.npz') as sensed, np.load(DATA / f'pairs-{phase}.npz') as cached:
        stamps = sensed['stamps']
        odom = planar(sensed['body'])
        score, inliers = cached['similarities'], cached['inliers']
        rank = np.argsort(-score, axis=1, kind='stable')[:, :N_CANDIDATES]
        labels = np.asarray(mapping['camera_places'])
        positions = np.asarray(mapping['camera_xy'])
        inv_rig = np.linalg.inv(rig)
        candidates = []
        for t, ids in enumerate(rank):
            row = []
            for i in ids:
                relative = cached['relative_pose'][t, i]
                if inliers[t, i] == 0 or not np.isfinite(relative).all():
                    continue
                estimate = planar(optical[i] @ np.linalg.inv(relative) @ inv_rig)
                d = np.linalg.norm(positions - estimate[:2, 2], axis=1)
                anchor = d.argmin()
                if d[anchor] <= support_radius:
                    row.append(Hypothesis(int(i), int(anchor), int(labels[anchor]), float(score[t, i]),
                                          int(inliers[t, i]), estimate))
            candidates.append(row)
    times = (stamps - stamps[0]) * 1e-9
    return stamps, times, odom, score, candidates


def truth_labels(phase, mapping, rig):
    indices = mapping['keyframes']
    reference = np.load(DATA / 'survey/evaluation-only-poses.npy')[indices] @ np.linalg.inv(rig)
    truth = np.load(DATA / phase / 'evaluation-only-poses.npy') @ np.linalg.inv(rig)
    xy = truth[:, :2, 3]
    label, distance, margin = project_places(xy, reference[:, :2, 3], np.asarray(mapping['camera_places']))
    close = distance <= SUPPORT_RADIUS
    # Measure reverse appearance only where no sampled heading within 0.6 m faces the same way.
    d = cdist(xy, reference[:, :2, 3])
    cos = truth[:, :2, 0] @ reference[:, :2, 0].T
    reverse = ((d <= .6).any(axis=1) & np.all((d > .6) | (cos < 0), axis=1))
    return label, close, close & (margin >= BOUNDARY_MARGIN), reverse


def summarize(pred, truth):
    labels, known, core, reverse = truth
    pred = np.asarray(pred)
    def counts(mask):
        return {'frames': int(mask.sum()), 'correct': int((mask & (pred == labels)).sum()),
                'wrong': int((mask & (pred >= 0) & (pred != labels)).sum()), 'rejected': int((mask & (pred < 0)).sum())}
    return {'known': counts(known), 'interior': counts(core), 'boundary': counts(known & ~core),
            'opposite_view': counts(known & reverse), 'outside_support': int((~known).sum()),
            'outside_rejected': int(((pred < 0) & ~known).sum())}


def inference(candidates, times, odom, paths, limits, threshold, minimum, mode, trace=False, budget=None):
    frames = [[h for h in hs if h.inliers >= threshold] for hs in candidates]
    predictions, records = [], []
    for index, row in enumerate(frames):
        graph, evidence = consistency(frames, times, odom, paths, limits, index, mode, budget)
        supports = current_support(graph, index)
        ranked = sorted(row, key=lambda a: -len(supports[a.reference]))
        best = ranked[0] if ranked else None
        enough = best is not None and len(supports[best.reference]) >= minimum
        # When equally supported paths imply different places, keep both visible and abstain.
        tie = enough and any(h.place != best.place and len(supports[h.reference]) == len(supports[best.reference])
                            for h in ranked[1:])
        winner = best if enough and not tie else None
        predictions.append(winner.place if winner else -1)
        if trace:
            records.append({
                'frame_only': row[0].place if row else -1, 'chosen': predictions[-1],
                'chosen_reference': winner.reference if winner else None,
                'state': 'ambiguous' if tie else 'accepted' if enough else 'insufficient_support',
                'candidates': [{'reference': h.reference, 'anchor': h.anchor, 'place': h.place,
                                'cosine': h.score, 'inliers': h.inliers, 'support': len(supports[h.reference]),
                                'clique': supports[h.reference]} for h in row],
                'edges': [list(edge) for edge in graph.edges], 'gates': evidence,
            })
    return predictions, records


def baselines(mapping, obs, threshold):
    _, t, _, score, candidates = obs
    labels = np.asarray(mapping['camera_places'])
    place_scores = node_scores(score, [str(p) for p in labels], [str(p) for p in np.unique(labels)])
    adjacency = np.zeros((place_scores.shape[1], place_scores.shape[1]))
    for a, b in mapping['place_traversals']:
        adjacency[a, b] = adjacency[b, a] = 1
    return {'cosplace': labels[score.argmax(axis=1)],
            'hmm_physical': filter_sequence(place_scores, t, adjacency, temperature=.07, rate=.2, recovery=.02).argmax(axis=1),
            'frame_pnp': [next((h.place for h in row if h.inliers >= threshold), -1) for row in candidates]}


def bridge_rejections(mapping, obs, rows, paths, limits, route_gate):
    """Coast only from a visually confirmed hypothesis and only within its time horizon."""
    _, times, odom, _, candidates = obs
    xy = np.asarray(mapping['camera_xy'])
    labels = np.asarray(mapping['camera_places'])
    predictions, anchor = [], None
    sources = []
    for i, row in enumerate(rows):
        if row['chosen_reference'] is not None:
            anchor = (i, next(h for h in candidates[i] if h.reference == row['chosen_reference']))
        place, origin = row['chosen'], 'visual'
        if place < 0 and row['state'] != 'ambiguous' and anchor is not None:
            j, h = anchor
            if times[i] - times[j] <= limits.window_s:
                delta = np.linalg.solve(odom[j], odom[i])
                expected = (h.pose @ delta)[:2, 2]
                length = np.linalg.norm(np.diff(odom[j:i + 1, :2, 2], axis=0), axis=1).sum()
                mask = paths[h.anchor] <= length + limits.route_slack_m if route_gate else np.ones(len(xy), dtype=bool)
                label, distance, margin = project_places(expected[None], xy[mask], labels[mask])
                if distance[0] <= limits.position_m and margin[0] >= BOUNDARY_MARGIN:
                    place, origin = int(label[0]), 'odometry'
        predictions.append(place)
        sources.append(origin if place >= 0 else 'rejected')
    return predictions, sources


def signatures():
    return {f: sha(DATA / f) for f in ('map-poses.npz', 'map/edges_trav.txt', 'map/edges_covis.txt',
                                     'map/database_descriptors.txt', 'pairs-dev.npz')}


def view_sequence(mapping, optical, rig, obs, paths, limits, route_gate):
    """Score current reference views by where the observed short motion predicts earlier views."""
    _, times, odom, score, _ = obs
    body = planar(optical @ np.linalg.inv(rig))
    relative = np.linalg.inv(body)[:, None] @ body[None]
    labels = np.asarray(mapping['camera_places'])
    percentile = np.argsort(np.argsort(score, axis=1, kind='stable'), axis=1, kind='stable') / (score.shape[1] - 1)
    results, leaders = [], []
    for i, t in enumerate(times):
        observations = [percentile[i]]
        for j in range(np.searchsorted(times, t - limits.window_s), i):
            delta = np.linalg.solve(odom[i], odom[j])
            error = np.linalg.norm(relative[..., :2, 2] - delta[:2, 2], axis=-1)
            yaw = (delta[:2, :2].T @ relative[..., :2, :2])
            valid = (error <= limits.position_m) & (yaw[..., 0, 0] >= np.cos(np.radians(limits.angle_deg)))
            if route_gate:
                travel = np.linalg.norm(np.diff(odom[j:i + 1, :2, 2], axis=0), axis=1).sum()
                valid &= paths <= travel + limits.route_slack_m
            support = np.where(valid, percentile[j][None], -1.).max(axis=1)
            observations.append(np.where(support < 0, .5, support))
        sequence = np.mean(observations, axis=0)
        ranked = np.argsort(-sequence, kind='stable')
        results.append(int(labels[ranked[0]]))
        first_per_place = np.sort(np.unique(labels[ranked], return_index=True)[1])
        leaders.append([{'place': int(labels[k]), 'reference': int(k), 'score': float(sequence[k])}
                        for k in ranked[first_per_place[:3]]])
    return results, leaders


def rgb_parameters(config):
    return Limits(0., 0., config['route_slack_m'], config['window_s']), config['speed_mps']


def freeze(mapping, optical, rig, paths):
    obs = load_observations('dev', mapping, optical, rig)
    _, t, o, _, candidates = obs
    gt = truth_labels('dev', mapping, rig)
    trials, best = [], None
    for threshold, xy, yaw, slack in product((12, 30), (.32, .55, .8), (20., 35.), (.65, 1.2)):
        limits = Limits(xy, yaw, slack, 6.2)
        for min_support in (2, 3):
            pred, _ = inference(candidates, t, o, paths, limits, threshold, min_support, 'joint')
            stats = summarize(pred, gt)['known']
            # Lexicographic objective. Count more correct decisions first and fewer false acceptances second.
            key = (stats['correct'], -stats['wrong'])
            trial = {**asdict(limits), 'threshold': threshold, 'minimum': min_support, 'known': stats}
            trials.append(trial)
            if best is None or key > best[0]:
                best = (key, trial)
    view_trials = []
    for xy, yaw, seconds in product((.55, .85, 1.15), (30., 50.), (3.3, 6.2)):
        limits = Limits(xy, yaw, best[1]['route_slack_m'], seconds)
        prediction, _ = view_sequence(mapping, optical, rig, obs, paths, limits, True)
        view_trials.append({**asdict(limits), 'known': summarize(prediction, gt)['known']})
    view_best = max(view_trials, key=lambda a: a['known']['correct'])
    rgb_trials = []
    for speed, slack in product((.25, .4, .65), (.4, .8)):
        rgb = {'speed_mps': speed, 'route_slack_m': slack, 'window_s': 6.2}
        limits, _ = rgb_parameters(rgb)
        pred, _ = inference(candidates, t, None, None, limits, best[1]['threshold'], best[1]['minimum'],
                            'rgb_route', budget=RouteBudget(paths, speed))
        rgb['known'] = summarize(pred, gt)['known']
        rgb_trials.append(rgb)
    rgb_best = max(rgb_trials, key=lambda a: (a['known']['correct'], -a['known']['wrong']))
    ambiguity = Counter()
    for row in candidates:
        qualified = [h for h in row if h.inliers >= best[1]['threshold']]
        ambiguity.update({tuple(sorted((a.place, b.place))) for a, b in combinations(qualified, 2)
                          if a.place != b.place and paths[a.anchor, b.anchor] >= 2.})
    write_json(OUT / 'development_ambiguity.json', [[a,b,n] for (a,b),n in sorted(ambiguity.items()) if n >= 2])
    write_json(OUT / 'map.json', mapping)
    write_json(OUT / 'frozen.json', {'inputs': signatures(), 'chosen': best[1], 'trials': trials,
                                    'view_sequence': view_best, 'view_trials': view_trials,
                                    'rgb': rgb_best, 'rgb_trials': rgb_trials, 'map_sha256': sha(OUT / 'map.json')})
    print('chosen on dev', best[1], flush=True)
    print('view sequence on dev', view_best, flush=True)
    print('RGB route on dev', rgb_best, flush=True)


def evaluate(phase, mapping, optical, rig, paths):
    frozen = read(OUT / 'frozen.json')
    if signatures() != frozen['inputs'] or sha(OUT / 'map.json') != frozen['map_sha256']:
        raise ValueError('Frozen map and development measurements have changed')
    config = frozen['chosen']
    limits = Limits(*(config[k] for k in ('position_m', 'angle_deg', 'route_slack_m', 'window_s')))
    minimum, threshold = config['minimum'], config['threshold']
    obs = load_observations(phase, mapping, optical, rig)
    stamps, t, o, score, candidates = obs
    pred = baselines(mapping, obs, threshold)
    started = time.monotonic()
    for mode in ('route', 'motion', 'joint_unsigned', 'joint'):
        pred[mode], rows = inference(candidates, t, o, paths, limits, threshold, minimum, mode, trace=(mode == 'joint'))
    rgb_limits, speed = rgb_parameters(frozen['rgb'])
    xy = np.asarray(mapping['camera_xy'])
    for mode, distance in (('rgb_time', np.zeros_like(paths)), ('rgb_euclidean', cdist(xy, xy)), ('rgb_route', paths)):
        pred[mode], rgb_rows = inference(candidates, t, None, None, rgb_limits, threshold, minimum, mode,
                                        trace=(mode == 'rgb_route'), budget=RouteBudget(distance, speed))
    pred['joint_coast_no_graph'], _ = bridge_rejections(mapping, obs, rows, paths, limits, False)
    pred['joint_coast'], sources = bridge_rejections(mapping, obs, rows, paths, limits, True)
    view_config = frozen['view_sequence']
    view_limits = Limits(*(view_config[k] for k in asdict(limits)))
    pred['view_sequence_no_route'], _ = view_sequence(mapping, optical, rig, obs, paths, view_limits, False)
    pred['view_sequence'], view_hypotheses = view_sequence(mapping, optical, rig, obs, paths, view_limits, True)
    for i, row in enumerate(rows):
        row.update(stamp=int(stamps[i]), time_s=float(t[i]),
                   hypotheses={'cosplace': int(pred['cosplace'][i]), 'hmm': int(pred['hmm_physical'][i]),
                               'route': int(pred['route'][i]), 'motion': int(pred['motion'][i]),
                               'coast': int(pred['joint_coast'][i]), 'coast_source': sources[i],
                               'rgb_route': int(pred['rgb_route'][i]), 'rgb_euclidean': int(pred['rgb_euclidean'][i]),
                               'unsigned': int(pred['joint_unsigned'][i]),
                               'sequence_no_route': int(pred['view_sequence_no_route'][i])},
                   rgb_route=rgb_rows[i],
                   view_sequence=view_hypotheses[i],
                   window={str(k): {str(h.reference): h.place for h in candidates[k] if h.inliers >= threshold}
                           for k in range(np.searchsorted(t, t[i] - limits.window_s), i + 1)})
    write_json(OUT / f'{phase}-hypotheses.json', rows)
    gt = truth_labels(phase, mapping, rig)
    write_json(OUT / f'{phase}-labels.json', [{'place': int(g), 'inside': bool(k), 'interior': bool(c), 'reverse': bool(r)}
                                            for g,k,c,r in zip(*gt, strict=True)])
    changed = {}
    labels, known, _, _ = gt
    cases = {}
    for name in ('joint', 'joint_unsigned', 'rgb_route', 'view_sequence'):
        changed[name] = Counter()
        cases[name] = []
        for i, (frame, result) in enumerate(zip(pred['frame_pnp'], pred[name], strict=True)):
            if known[i] and result != frame:
                outcome = lambda p: 'correct' if p == labels[i] else 'rejected' if p < 0 else 'wrong'
                changed[name][f'{outcome(frame)}_to_{outcome(result)}'] += 1
                if frame >= 0 and result == labels[i]:
                    cases[name].append({'frame':i, 'time_s':float(t[i]), 'from':int(frame), 'to':int(result)})
    # Matched-coverage frame-only control. Rank by existing confidence; the budget is the graph's acceptance count.
    qualified = [next((h for h in row if h.inliers >= threshold), None) for row in candidates]
    for method, confidence in product(('joint', 'rgb_route'), ('score', 'inliers')):
        budget = np.count_nonzero(np.asarray(pred[method])[known] >= 0)
        ranked = sorted((i for i in np.flatnonzero(known) if qualified[i] is not None),
                        key=lambda i: -getattr(qualified[i], confidence))[:budget]
        matched = np.full(len(t), -1)
        matched[ranked] = np.asarray(pred['frame_pnp'])[ranked]
        pred[f'frame_at_{method}_coverage_{confidence}'] = matched
    true_body = planar(np.load(DATA / phase / 'evaluation-only-poses.npy') @ np.linalg.inv(rig))
    xy_step = (np.linalg.inv(true_body[:-1]) @ true_body[1:])[:, :2, 2]
    sideways = np.r_[False, (abs(xy_step[:,1]) > abs(xy_step[:,0])) & (np.linalg.norm(xy_step, axis=1) >= .10)]
    result = {'frames': len(t), 'duration_s': float(t[-1]), 'inference_and_scoring_s': time.monotonic() - started,
              'pairs_sha256': sha(DATA / f'pairs-{phase}.npz'), 'frozen_sha256': sha(OUT / 'frozen.json'),
              'methods': {name: summarize(values, gt) for name, values in pred.items()}, 'changes': changed,
              'sideways': {name: summarize(values, (labels, known & sideways, gt[2], gt[3]))['known']
                           for name, values in pred.items()}, 'cases': cases, 'coast_sources': dict(Counter(sources))}
    write_json(OUT / f'{phase}-summary.json', result)
    print(phase, {k: v['known'] for k, v in result['methods'].items()}, changed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'dev', 'eval', 'graph'))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    data = make_map()
    if args.stage == 'freeze':
        freeze(*data)
    else:
        evaluate(args.stage, *data)


if __name__ == '__main__':
    main()
