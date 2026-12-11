#!/usr/bin/env python3
"""Audit the hypothesis bottleneck and compare place-level observations on cached Bookstore passes."""

import argparse
from collections import Counter
import os
import sys
import time

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp, softmax

from lab_bookstore_topology import DATA, BOUNDARY_MARGIN, N_CANDIDATES, SUPPORT_RADIUS, load_observations, make_map, summarize, truth_labels
from lab_litevloc import ROOT, read, sha, upstream_paths

sys.path.insert(0, str(ROOT))
from uirs.methods.place_consensus import project_places
from uirs.methods.place_evidence import conditional_fit, impostor_evidence, place_log_evidence, select_by_risk, visibility_evidence
from uirs.research.lab import write_json
from uirs.workflows.sequence_localization import node_scores

OUT = DATA / 'topology' / 'place-evidence'
MIN_INLIERS = 12
POSE_KERNEL_M = .50
PASSES = ('dev', 'eval', 'graph')


def quotient(membership, links):
    return sorted({tuple(sorted((int(membership[a]), int(membership[b])))) for a, b, *_ in links
                   if membership[a] != membership[b]})


def adjacency(n, edges):
    graph = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        graph[i, j] = graph[j, i] = True
    return graph


def geodesic_partition(mapping):
    """Assign cameras to matched-budget geodesic Voronoi cells on the surveyed graph."""
    n = len(mapping['camera_places'])
    lengths = np.zeros((n, n))
    authorized = {tuple(sorted((a, b))) for a, b, _ in mapping['camera_covis']}
    supported = [link for link in mapping['revisit_links'] if tuple(sorted(link[:2])) in authorized]
    for a, b, length in mapping['camera_traversals'] + supported:
        lengths[a, b] = lengths[b, a] = max(length, 1e-4)
    route = shortest_path(lengths, directed=False)
    seeds = [int(np.argmin(route.sum(axis=1)))]
    while len(seeds) < len(mapping['centers']):
        seeds.append(int(route[:, seeds].min(axis=1).argmax()))
    membership = route[:, seeds].argmin(axis=1)
    xy = np.asarray(mapping['camera_xy'])
    for p in range(len(seeds)):
        ids = np.flatnonzero(membership == p)
        if len(ids) == 0 or not np.isfinite(shortest_path(lengths[np.ix_(ids, ids)]))[0].all():
            raise ValueError(f'Geodesic Voronoi cell {p} is disconnected')
    return {**mapping, 'camera_places': membership.tolist(), 'revisit_links': supported,
            'centers': xy[seeds].tolist(), 'seeds': seeds,
            'place_traversals': quotient(membership, mapping['camera_traversals'] + supported),
            'place_covis': quotient(membership, mapping['camera_covis']),
            'place_alias': quotient(membership, mapping['visual_alias'])}


def route_costs(mapping, links=None):
    links = mapping['place_traversals'] if links is None else links
    return shortest_path(adjacency(len(mapping['centers']), links), directed=False, unweighted=True)


def degree_nulls(graph):
    """Use deterministic degree-matched control graphs with different neighbors."""
    source = nx.from_numpy_array(graph)
    if len(source.edges) < 3:
        return []
    controls = []
    for seed in range(8):
        sampled = source.copy()
        nx.double_edge_swap(sampled, nswap=len(source.edges), max_tries=1000, seed=seed)
        controls.append(nx.to_numpy_array(sampled, dtype=bool))
    return controls


def evidence(phase, mapping, optical, rig, gallery, controls, expanded):
    """Derive finite features for every place. Ground-truth data is absent here."""
    stamps, times, _, score, estimates = load_observations(phase, mapping, optical, rig, support_radius=np.inf)
    membership = np.asarray(mapping['camera_places'])
    positions = np.asarray(mapping['camera_xy'])
    n = len(mapping['centers'])
    place_labels = [str(x) for x in membership]
    place_ids = list(map(str, range(n)))
    kmax = node_scores(score, place_labels, place_ids)
    direct = place_log_evidence(score, membership)
    covis = adjacency(n, mapping['place_covis'])
    same = membership[:, None] == membership[None, :]
    base_rare = place_log_evidence(impostor_evidence(score, gallery, same), membership, temperature=1.)
    graph_rare = place_log_evidence(impostor_evidence(score, gallery, same | covis[np.ix_(membership, membership)]),
                                    membership, temperature=1.)
    vote_pose, vote_reference, soft_pose = (np.zeros_like(direct) for _ in range(3))
    frame_pnp, geometry = [], []
    for i, row in enumerate(estimates):
        distances = cdist(np.asarray([h.pose[:2, 2] for h in row]).reshape(-1, 2), positions)
        admitted = [h for h, d in zip(row, distances, strict=True) if d[h.anchor] <= SUPPORT_RADIUS]
        geometry.append(admitted)
        qualified = [h for h in admitted if h.inliers >= MIN_INLIERS]
        frame_pnp.append(qualified[0].place if qualified else -1)
        for h in qualified:
            count = np.log1p(h.inliers)
            vote_pose[i, h.place] = max(vote_pose[i, h.place], count)
            p = membership[h.reference]
            vote_reference[i, p] = max(vote_reference[i, p], count)
        for h, dist in zip(row, distances, strict=True):
            if h.inliers >= MIN_INLIERS:
                per_place = np.array([dist[membership == p].min() for p in range(n)])
                evidence = np.log1p(h.inliers) * np.exp(-.5 * (per_place / POSE_KERNEL_M)**2)
                soft_pose[i] = np.maximum(soft_pose[i], evidence)
    neighbor = visibility_evidence(direct, covis)
    features = {'rgb': [direct], 'rgb_pose': [direct, vote_pose], 'rgb_reference': [direct, vote_reference],
                'rgb_optional': [direct, vote_pose, vote_reference], 'rgb_covis': [direct, neighbor],
                'rgb_optional_covis': [direct, vote_pose, vote_reference, neighbor],
                'rgb_soft_pose': [direct, soft_pose], 'rgb_soft_pose_covis': [direct, soft_pose, neighbor],
                'rgb_rarity': [direct, base_rare], 'rgb_rarity_covis': [direct, graph_rare],
                'rgb_optional_physical_neighbors': [direct, vote_pose, vote_reference,
                                                    visibility_evidence(direct, adjacency(n, mapping['place_traversals']))]}
    for i, graph in enumerate(controls):
        background = visibility_evidence(direct, graph)
        features[f'rgb_covis_null_{i}'] = [direct, background]
        features[f'fusion_null_{i}'] = [direct, vote_pose, vote_reference, background]
    rich_max = None
    if expanded is not None:
        rich_scores = expanded[phase]
        rich_membership = membership[expanded['anchor']]
        rich_max = node_scores(rich_scores, [str(p) for p in rich_membership], place_ids)
        rich = place_log_evidence(rich_scores, rich_membership)
        features.update(rgb_survey=[rich], rgb_survey_optional=[rich, vote_pose, vote_reference],
                        rgb_survey_optional_covis=[rich, vote_pose, vote_reference, visibility_evidence(rich, covis)])
    return {name: np.stack(items, axis=2) for name, items in features.items()}, {
        'stamps': stamps, 'times': times, 'score': score, 'geometry': geometry, 'rgb_max': kmax, 'rgb_pool': direct,
        'frame_pnp': np.asarray(frame_pnp), 'covis_signal': neighbor, 'vote_pose': vote_pose,
        'vote_reference': vote_reference, 'rgb_survey_max': rich_max,
    }


def candidate_audit(phase, mapping, info, truth):
    label, known, *_ = truth
    n = len(label)
    membership = np.asarray(mapping['camera_places'])
    nearest = np.argsort(-info['score'], axis=1, kind='stable')[:, :N_CANDIDATES]
    raw_match = membership[nearest] == label[:, None]
    with np.load(DATA / f'pairs-{phase}.npz') as cache:
        passed = np.take_along_axis(cache['inliers'], nearest, axis=1) >= MIN_INLIERS
        finite = np.isfinite(np.take_along_axis(cache['relative_pose'], nearest[..., None, None], axis=1)).all(axis=(2, 3))
    raw = raw_match.any(axis=1)
    projected = np.asarray([any(h.place == p and h.inliers >= MIN_INLIERS for h in row)
                            for p, row in zip(label, info['geometry'], strict=True)])
    before_projection = (raw_match & passed & finite).any(axis=1)
    # Partition failures of same-place retrieval and expose legitimate cross-place geometric recovery separately.
    raw_place = np.argsort(-info['rgb_pool'], axis=1, kind='stable')
    appears = lambda k: (raw_place[:, :k] == label[:, None]).any(axis=1)
    states = np.where(raw & projected, 'both', np.where(raw, 'appearance_only', np.where(projected, 'geometry_only', 'neither')))
    decisions = read(DATA / 'topology' / f'{phase}-hypotheses.json')
    verdicts = Counter()
    for i in np.flatnonzero(known & projected):
        decision = decisions[i]['rgb_route']
        if decision['chosen'] < 0:
            verdicts[decision['state']] += 1
        else:
            verdicts['correct' if decision['chosen'] == label[i] else 'wrong'] += 1
    return {
        'frames': n, 'known_frames': int(known.sum()), 'top5_cameras_have_true_place': int((raw & known).sum()),
        'true_place_camera_passes_inliers_and_finite': int((before_projection & known).sum()),
        'true_place_after_pose_projection': int((projected & known).sum()),
        'all_camera_place_top3': int((appears(3) & known).sum()), 'all_camera_place_top5': int((appears(5) & known).sum()),
        'paths': dict(Counter(states[known].tolist())), 'prior_rgb_route_when_true_candidate_available': dict(verdicts),
    }, states, projected


def truth_body(phase, rig, keyframes=None):
    pose = np.load(DATA / phase / 'evaluation-only-poses.npy')
    if keyframes is not None:
        pose = pose[keyframes]
    return (pose @ np.linalg.inv(rig))[:, :2, 3]


def topology_audit(mapping, rig):
    membership = np.asarray(mapping['camera_places'])
    gt = truth_body('survey', rig, mapping['keyframes'])
    traveled = nx.Graph()
    traveled.add_nodes_from(range(len(membership)))
    traveled.add_weighted_edges_from(mapping['camera_traversals'])
    revisits = traveled.copy()
    revisits.add_weighted_edges_from(mapping['revisit_links'])
    group_components, diameters, sizes = [], [], []
    for p in range(len(mapping['centers'])):
        ids = np.flatnonzero(membership == p)
        sizes.append(len(ids))
        group_components.append([nx.number_connected_components(g.subgraph(ids)) for g in (traveled, revisits)])
        diameters.append(float(pdist(gt[ids]).max()) if len(ids) > 1 else 0.)
    edges = {tuple(e) for e in mapping['place_traversals']}
    result = {'place_sizes': sizes, 'components_per_place_recorded_only_and_with_revisits': group_components,
              'truth_diameter_m': diameters, 'camera_traversals': len(mapping['camera_traversals']),
              'place_traversals': len(edges), 'place_cycles': len(edges) - len(sizes) + 1,
              'cross_place_covis_also_traversed': len(edges & set(map(tuple, mapping['place_covis']))),
              'cross_place_covis': len(mapping['place_covis']), 'revisit_count': len(mapping['revisit_links']),
              'revisits_gt_distance_above_0.55m': int(sum(np.linalg.norm(gt[a]-gt[b]) > .55 for a,b,*_ in mapping['revisit_links']))}
    for phase in ('dev', 'eval', 'graph'):
        # Dense evaluation tracks only audit the survey graph. They never add transitions to it.
        motion = read(DATA / f'{phase}-rgbd' / 'motion-evaluation-only.json')
        xy = np.array([[row['x'], row['y']] for row in motion])
        place, distance, margin = project_places(xy, gt, membership)
        arc = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        interior = np.flatnonzero((distance <= SUPPORT_RADIUS) & (margin >= BOUNDARY_MARGIN))
        observed, missing = Counter(), Counter()
        for a,b in zip(interior[:-1], interior[1:]):
            if place[a] == place[b] or (arc[b] - arc[a]) > 1.15 or len(set(place[a:b + 1])) != 2:
                continue
            pair = tuple(sorted((int(place[a]), int(place[b]))))
            observed[pair] += 1
            if pair not in edges:
                missing[pair] += 1
        result[phase] = {'observed_crossings': sum(observed.values()), 'distinct_pairs': len(observed),
                         'missing': [[*edge, count] for edge,count in sorted(missing.items())]}
    return result


def metrics(pred, posterior, truth, routes, query_xy, reference_xy, membership):
    labels, known, *_ = truth
    output = summarize(pred, truth)
    i = np.flatnonzero(known & (pred >= 0))
    d = cdist(query_xy[i], reference_xy)
    best = np.where(pred[i, None] == membership[None], d, np.inf).min(axis=1)
    output['within_1.15m_of_a_camera_in_predicted_place'] = int((best <= SUPPORT_RADIUS).sum())
    output['mean_graph_hops_when_answered'] = float(routes[pred[i], labels[i]].mean()) if len(i) else None
    if posterior is not None:
        matched = posterior[np.flatnonzero(known), labels[known]]
        output['NLL'] = float(-np.log(np.clip(matched, 1e-12, None)).mean())
        rank = np.argsort(-posterior, axis=1, kind='stable')
        output['top3'] = int(((rank[:, :3] == labels[:, None]).any(axis=1) & known).sum())
    return output


def encode_changes(rows, label, known):
    cases = {}
    comparisons = [('frame_pnp','rgb_optional'), ('rgb','rgb_optional'), ('rgb','rgb_covis'),
                   ('rgb_optional','rgb_optional_covis'), ('rgb_optional','graph_risk')]
    if 'rgb_survey_optional_covis' in rows[0]['predictions']:
        comparisons.extend([('rgb_optional_covis', 'rgb_survey_optional_covis'),
                            ('frame_pnp', 'rgb_survey_optional_covis')])
    for base, method in comparisons:
        repair, harm = [], []
        for i,row in enumerate(rows):
            before, after = row['predictions'][base], row['predictions'][method]
            if known[i] and before != after:
                if after == label[i]:
                    repair.append(i)
                if before == label[i]:
                    harm.append(i)
        cases[f'{base}_to_{method}'] = {'repaired': repair, 'harmed': harm}
    return cases


def matched_coverage(posterior, predictions, truth):
    labels, known, *_ = truth
    answered = known & (predictions['frame_pnp'] >= 0)
    budgets = {'frame_pnp': int(answered.sum()),
               'prior_rgb_route': int((known & (predictions['prior_rgb_route'] >= 0)).sum())}
    result = {}
    for name in ('rgb', 'rgb_optional', 'rgb_optional_covis', 'rgb_survey_optional_covis', 'rgb_soft_pose_covis'):
        if name not in posterior:
            continue
        confidence = posterior[name].max(axis=1)
        eligible = np.flatnonzero(known)
        order = eligible[np.argsort(-confidence[eligible], kind='stable')]
        pred = predictions[name]
        result[name] = {base: {'accepted': budget, 'correct': int((pred[order[:budget]] == labels[order[:budget]]).sum())}
                        for base, budget in budgets.items()}
        result[name]['correct_on_pnp_refusals'] = int(((pred == labels) & known & ~answered).sum())
    return result


def run_partition(name, mapping, optical, rig, gallery, phases, expanded, frozen=None):
    membership = np.asarray(mapping['camera_places'])
    covis = adjacency(len(mapping['centers']), mapping['place_covis'])
    controls = degree_nulls(covis) if name == 'euclidean' else []
    routes = route_costs(mapping)
    euclidean = cdist(mapping['centers'], mapping['centers'])
    if not np.isfinite(routes).all():
        raise ValueError('The place graph has a disconnected component')
    reference_xy = truth_body('survey', rig, mapping['keyframes'])
    fitted = {} if frozen is None else frozen[name]
    output = {}
    for phase in phases:
        x, info = evidence(phase, mapping, optical, rig, gallery, controls, expanded)
        gt = truth_labels(phase, mapping, rig)
        lab, known, *_ = gt
        if phase == 'dev' and frozen is None:
            fitted = {key: conditional_fit(array[known], lab[known]).tolist() for key,array in x.items()}
        p = {key: softmax(array @ fitted[key], axis=1) for key,array in x.items()}
        neutral = logsumexp(info['rgb_pool'], axis=1) - np.log(info['rgb_pool'].shape[1])
        covis_delta = (info['covis_signal'] - neutral[:, None]) * fitted['rgb_optional_covis'][-1]
        # Counterfactual at fixed coefficients: neutralizing the graph leaves every other term identical.
        p['rgb_optional_covis_neutral'] = softmax(x['rgb_optional_covis'] @ fitted['rgb_optional_covis'] - covis_delta, axis=1)
        p.update(rgb_max=softmax(info['rgb_max']/.07, axis=1), rgb_pool=softmax(info['rgb_pool'], axis=1))
        if expanded is not None:
            p['rgb_survey_max'] = softmax(info['rgb_survey_max']/.07, axis=1)
        predictions = {key: values.argmax(axis=1) for key,values in p.items()}
        predictions.update(frame_pnp=info['frame_pnp'], graph_risk=select_by_risk(p['rgb_optional'], routes),
                           euclidean_risk=select_by_risk(p['rgb_optional'], euclidean))
        # Compare with the immediately previous VPR decisions, with no recomputation.
        if name == 'euclidean':
            old = read(DATA / 'topology' / f'{phase}-hypotheses.json')
            predictions['prior_rgb_route'] = np.array([row['rgb_route']['chosen'] for row in old])
        qxy = truth_body(phase, rig)
        summary = {k: metrics(pred, p.get(k), gt, routes, qxy, reference_xy, membership) for k,pred in predictions.items()}
        for prefix in ('rgb_covis_null_', 'fusion_null_'):
            nulls = [v for k,v in summary.items() if k.startswith(prefix)]
            if nulls:
                summary[prefix+'distribution'] = {'trials': len(nulls), 'correct': [v['known']['correct'] for v in nulls],
                                                   'NLL': [v['NLL'] for v in nulls]}
        print(name, phase, {k: v['known']['correct'] for k,v in summary.items()
                            if not k.startswith(('rgb_covis_null_', 'fusion_null_'))}, flush=True)
        if name == 'euclidean':
            diagnostic, states, available = candidate_audit(phase, mapping, info, gt)
            decide = []
            for i, (stamp,time) in enumerate(zip(info['stamps'], info['times'], strict=True)):
                row = {'stamp': int(stamp), 'time_s': float(time), 'sources': str(states[i]),
                       'predictions': {k:int(pred[i]) for k,pred in predictions.items()
                                       if not k.startswith(('rgb_covis_null_', 'fusion_null_'))},
                       'rgb_probabilities': p['rgb'][i].tolist(), 'fused_probabilities': p['rgb_optional'][i].tolist(),
                       'covis_probabilities': p['rgb_optional_covis'][i].tolist(),
                       'survey_probabilities': p['rgb_survey_optional_covis'][i].tolist() if expanded is not None else [],
                       'covis_delta_logit': covis_delta[i].tolist(), 'pose_evidence': info['vote_pose'][i].tolist(),
                       'reference_evidence': info['vote_reference'][i].tolist(),
                       'top_cameras': np.argsort(-info['score'][i], kind='stable')[:5].tolist(),
                       'ranked_geometry': [{'reference': h.reference, 'place': h.place, 'inliers': h.inliers}
                                           for h in info['geometry'][i] if h.inliers >= MIN_INLIERS]}
                decide.append(row)
            labels = [{'place': int(g), 'inside': bool(k), 'interior': bool(c), 'geometric_candidate': bool(a)}
                      for g,k,c,a in zip(lab,known,gt[2],available,strict=True)]
            write_json(OUT/f'{phase}-decisions.json', decide)
            write_json(OUT/f'{phase}-labels.json', labels)
            output[phase] = {'methods': summary, 'audit': diagnostic, 'changes': encode_changes(decide, lab, known),
                             'matched_coverage': matched_coverage(p, predictions, gt)}
        else:
            output[phase] = {'methods': summary}
    return output, fitted


def enrich():
    """Encode previously unused survey RGB with the existing CosPlace, without local matching."""
    os.environ.setdefault('UIRS_LITEVLOC_COSPLACE_ONLY', '1')
    upstream_paths()
    import cv2
    from vpr_descriptor import CosPlaceExtractor

    model = CosPlaceExtractor(device='cpu')
    cv2.setNumThreads(1)
    started = time.monotonic()
    keyframes = np.load(DATA/'map-poses.npz')['keyframes']
    gallery = np.loadtxt(DATA/'map/database_descriptors.txt', usecols=range(1,257)).astype(np.float32)
    survey = dict(np.load(DATA/'survey/inputs.npz'))
    count = len(survey['stamps'])
    descriptors = np.empty((count, gallery.shape[1]), np.float32)
    descriptors[keyframes] = gallery

    def encode(phase, stamps):
        values = []
        for stamp in stamps:
            image = cv2.imread(str(DATA/phase/f'{stamp}.png'))
            values.append(model.extract(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        return np.asarray(values, dtype=np.float32)

    new = np.setdiff1d(np.arange(count), keyframes)
    descriptors[new] = encode('survey', survey['stamps'][new])
    poses = np.load(DATA/'map-poses.npz')['poses'] @ np.linalg.inv(survey['body_from_optical'])
    arc = np.r_[0., np.linalg.norm(np.diff(poses[:,:2,3], axis=0), axis=1).cumsum()]
    dist = np.abs(arc[:, None] - arc[keyframes])
    tie = np.abs(np.arange(count)[:, None] - keyframes)
    anchors = np.lexsort((tie, dist), axis=1)[:, 0]
    anchors[keyframes] = np.arange(len(keyframes))
    scores = {'anchor': anchors, 'survey_stamps': survey['stamps']}
    counts = {'survey': {'cached': len(keyframes), 'encoded': len(new)}}
    for phase in PASSES:
        stamps = np.load(DATA/phase/'inputs.npz')['stamps']
        previous = np.load(DATA/f'pairs-{phase}.npz')['similarities']
        native = DATA/'native-query-rgb/database_descriptors.txt'
        query = np.loadtxt(native, usecols=range(1,257)).astype(np.float32) if phase == 'eval' and native.is_file() else None
        reuse = query is not None and query.shape[0] == len(stamps) and np.allclose(query @ gallery.T, previous, atol=1e-5)
        if not reuse:
            query = encode(phase, stamps)
        current = query @ descriptors.T
        err = float(np.max(np.abs(current[:, keyframes] - previous)))
        if err > 1e-5:
            raise ValueError(f'{phase}: CosPlace configuration does not reproduce cached similarities ({err:g})')
        scores[phase] = current
        counts[phase] = {'cached': len(stamps) if reuse else 0, 'encoded': 0 if reuse else len(stamps), 'max_abs_error': err}
    np.savez_compressed(OUT/'survey-bank.npz', **scores)
    write_json(OUT/'survey-bank-metadata.json', {'counts': counts, 'elapsed_s': time.monotonic() - started,
                                               'sha256': sha(OUT/'survey-bank.npz')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('enrich', 'fit', 'evaluate'))
    parser.add_argument('--expanded', action='store_true', help='Use the cached bank of all survey views')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == 'enrich':
        enrich()
        return
    mapping, optical, rig, _ = make_map()
    comparison = geodesic_partition(mapping)
    files = ('map-poses.npz', 'map/edges_trav.txt', 'map/edges_covis.txt', 'map/database_descriptors.txt', 'pairs-dev.npz')
    inputs = {path: sha(DATA / path) for path in files}
    expanded = None
    if args.expanded:
        inputs['topology/place-evidence/survey-bank.npz'] = sha(OUT/'survey-bank.npz')
        with np.load(OUT/'survey-bank.npz') as bank:
            expanded = dict(bank)
    gallery = np.loadtxt(DATA / 'map/database_descriptors.txt', usecols=range(1,257))
    gallery = gallery @ gallery.T
    if args.stage == 'fit':
        first, a = run_partition('euclidean', mapping, optical, rig, gallery, ('dev',), expanded)
        second, b = run_partition('geodesic', comparison, optical, rig, gallery, ('dev',), expanded)
        write_json(OUT/'frozen.json', {'inputs': inputs, 'weights': {'euclidean': a, 'geodesic': b},
                                      'dev': {'euclidean': first['dev'], 'geodesic': second['dev']}})
    else:
        frozen = read(OUT/'frozen.json')
        if inputs != frozen['inputs']:
            raise ValueError('Development evidence has changed. Refit before scoring.')
        first, _ = run_partition('euclidean', mapping, optical, rig, gallery, PASSES[1:], expanded, frozen['weights'])
        second, _ = run_partition('geodesic', comparison, optical, rig, gallery, PASSES[1:], expanded, frozen['weights'])
        write_json(OUT/'summary.json', {'frozen_sha256': sha(OUT/'frozen.json'), 'euclidean': first, 'geodesic': second,
                                      'topology': {'euclidean': topology_audit(mapping, rig),
                                                   'geodesic': topology_audit(comparison, rig)}})
        write_json(OUT/'geodesic-map.json', comparison)


if __name__ == '__main__':
    main()
