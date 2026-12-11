#!/usr/bin/env python3
"""Freeze a visual ranking policy on development and score existing Bookstore passes."""

import argparse
from collections import Counter
from itertools import combinations
import numpy as np
from scipy.sparse.csgraph import shortest_path

from lab_bookstore_vpr import DATA, MODELS, OUT, checked_descriptor_cache, mapping, read, sha, write_json
from uirs.methods.place_evidence import conditional_fit
from uirs.methods.place_ranking import place_ranking, rank_places, reciprocal_rank_features, reciprocal_rank_fusion

BASELINE = 'cosplace'


def known_inputs():
    frozen = read(OUT/'inputs.json')
    if frozen['map_sha256'] != sha(DATA/'topology/map.json'):
        raise ValueError('Frozen map identity changed')
    if frozen['physical_graph_sha256'] != sha(DATA/'map/edges_trav.txt') or frozen['covisibility_sha256'] != sha(DATA/'map/edges_covis.txt'):
        raise ValueError('Frozen edge layers have changed')
    for key, digest in frozen['rgb_index_sha256'].items():
        if digest != sha(OUT/'index'/f'{key}.json'):
            raise ValueError(f'RGB index changed for {key}')
    return frozen


def scores(phase, names, membership):
    result, cameras = {}, {}
    for name in names:
        if name == BASELINE:
            with np.load(DATA/f'pairs-{phase}.npz') as prev:
                similarity = prev['similarities']
        else:
            checked_descriptor_cache(name, ('reference', phase))
            cached = OUT / name
            reference = np.load(cached/'reference.npy')
            query = np.load(cached/f'{phase}.npy')
            similarity = query @ reference.T
        result[name], cameras[name] = place_ranking(similarity, membership)
    return result, cameras


def labels(phase):
    gt = read(DATA/'topology'/f'{phase}-labels.json')
    prior = read(DATA/'topology'/f'{phase}-hypotheses.json')
    frames = read(OUT/'index'/f'{phase}.json')['frames']
    if [r['stamp'] for r in prior] != [r['stamp'] for r in frames] or len(gt) != len(frames):
        raise ValueError('RGB timestamps and frozen labels do not align')
    return {col: np.asarray([r[col] for r in gt]) for col in ('place', 'inside', 'interior', 'reverse')}


def graph_distances(m):
    transition = np.zeros((len(m['centers']),len(m['centers'])), dtype=bool)
    for a,b in m['place_traversals']:
        transition[a,b] = transition[b,a] = True
    return shortest_path(transition, directed=False, unweighted=True)


def metrics(place_scores, truth, distances):
    ranking = rank_places(place_scores)
    outcome = {}
    for name, mask in [('known',truth['inside']), ('interior',truth['interior']), ('opposite_view',truth['reverse'] & truth['inside'])]:
        predicted, expected = ranking[mask], truth['place'][mask]
        risks = distances[predicted[:,0], expected]
        outcome[name] = {'frames': len(expected), **{f'top{k}': int((predicted[:,:k] == expected[:,None]).any(axis=1).sum())
                                                    for k in (1,3,5)},
                         'at_least_three_hops': int((risks >= 3).sum())}
        if len(expected):
            outcome[name]['mean_hops'] = float(risks.mean())
            outcome[name]['balanced_top1'] = float(np.mean([(predicted[expected == p,0] == p).mean() for p in np.unique(expected)]))
    return outcome


def combine(result, choice):
    return result[choice[0]] if len(choice) == 1 else reciprocal_rank_fusion([result[name] for name in choice])


def percentile_margin(scores):
    """Use a scale-free first/second score separation within each model's score range."""
    ordered = np.sort(scores, axis=1)
    spread = ordered[:,-1] - ordered[:,0]
    return np.divide(ordered[:,-1] - ordered[:,-2], spread, out=np.zeros_like(spread), where=spread > 1e-10)


def policy_models(names):
    return {name: sha(OUT/name/'model.json') for name in names if name != BASELINE}


def choose(names, m, inputs):
    dev, _ = scores('dev', names, np.asarray(m['camera_places']))
    truth = labels('dev')
    dist = graph_distances(m)
    candidates = [(name,) for name in names] + list(combinations(names, 2))
    table = [{ 'models': option, 'scores': metrics(combine(dev, option), truth, dist)} for option in candidates]
    def key(row):
        results = row['scores']['known']
        return results['top1'], -len(row['models']), results['top3'], results['balanced_top1']
    order = sorted(table, key=key, reverse=True)
    selected = order[0]['models']
    single = next(row['models'] for row in order if len(row['models']) == 1)
    # Fixed operating point inspected separately. Learn only the development margin quantile.
    margin = percentile_margin(combine(dev, selected))[truth['inside']]
    threshold = float(np.quantile(margin,.25))
    policy = {'inputs': inputs, 'models': names, 'model_sha256': policy_models(names),
              'dev_pair_cache_sha256': sha(DATA/'pairs-dev.npz'),
              'chosen': selected, 'best_single': single, 'dev_margin_p25': threshold,
              'ranking': 'Place max cosine; mean reciprocal rank for pairs; stable place-ID ties', 'dev': order}
    write_json(OUT/'policy.json', policy)
    print('development choice', selected, 'best_single', single,
          'top1', order[0]['scores']['known']['top1'], flush=True)


def diagnostic_cases(phase, m, truth, model_scores, witnesses, chosen):
    """Record corrected and unresolved interior cases with explicit camera witnesses."""
    ranking = {name: rank_places(score) for name, score in model_scores.items()}
    expected = truth['place']
    predictions = ranking[chosen][:,0]
    base = ranking[BASELINE][:,0]
    distances = graph_distances(m)
    persistent = np.logical_and.reduce([order[:,0] != expected for name,order in ranking.items()])
    case_groups = {
        'fixed_interior': np.flatnonzero(truth['interior'] & (predictions == expected) & (base != expected)),
        'changed_to_wrong': np.flatnonzero(truth['interior'] & (predictions != expected) & (base == expected)),
        'shared_distant_error_interior': np.flatnonzero(truth['interior'] & persistent & (distances[predictions,expected] >= 3)),
    }
    rows = read(OUT/'index'/f'{phase}.json')['frames']
    evidence = []
    for kind, indices in case_groups.items():
        for i in indices:
            p = int(expected[i])
            cameras = {name: {'place': int(order[i,0]), 'true_place_rank': int(np.flatnonzero(order[i] == p)[0]) + 1,
                              'preferred_camera': int(witnesses[name][i,order[i,0]]),
                              'true_place_camera': int(witnesses[name][i,p])}
                       for name,order in ranking.items() if name in witnesses}
            evidence.append({'frame': int(i), 'stamp': rows[i]['stamp'], 'time_s': (rows[i]['stamp'] - rows[0]['stamp']) * 1e-9,
                             'kind': kind, 'truth': p, 'decision': int(predictions[i]), 'cosplace': int(base[i]),
                             'opposite_view': bool(truth['reverse'][i]), 'cameras': cameras})
    return {
        'winner_resolves_cosplace_error': int(((predictions == expected) & (base != expected) & truth['inside']).sum()),
        'winner_loses_cosplace_correct': int(((predictions != expected) & (base == expected) & truth['inside']).sum()),
        'all_methods_wrong': int((persistent & truth['inside']).sum()),
        'common_misses_top5': int((np.logical_and.reduce([~(r[:,:5] == expected[:,None]).any(axis=1) for r in ranking.values()]) & truth['inside']).sum()),
        'worst_confusions': [[*pair, count] for pair,count in Counter(zip(expected[(predictions!=expected) & truth['inside']].tolist(),
                                      predictions[(predictions!=expected) & truth['inside']].tolist())).most_common(8)],
        'case_count': {key: len(value) for key,value in case_groups.items()},
    }, evidence


def evaluate(m, inputs):
    policy = read(OUT/'policy.json')
    if inputs != policy['inputs'] or policy_models(policy['models']) != policy['model_sha256']:
        raise ValueError('Inputs changed after the development selection')
    if sha(DATA/'pairs-dev.npz') != policy['dev_pair_cache_sha256']:
        raise ValueError('Development CosPlace cache changed')
    membership = np.asarray(m['camera_places'])
    distance = graph_distances(m)
    runs = {}
    for phase in ('eval','graph'):
        result, cameras = scores(phase, policy['models'], membership)
        truth = labels(phase)
        result['selected'] = combine(result, policy['chosen'])
        result['best_single'] = combine(result, policy['best_single'])
        values = {name: metrics(matrix, truth, distance) for name,matrix in result.items()}
        ranking = rank_places(result['selected'])
        margin = percentile_margin(result['selected'])
        gt = truth['place']
        mask = truth['inside'] & (margin >= policy['dev_margin_p25'])
        selective = {'accepted': int(mask.sum()), 'correct': int((ranking[mask,0] == gt[mask]).sum()),
                     'known': int(truth['inside'].sum())}
        diagnosis, cases = diagnostic_cases(phase, m, truth, result, cameras, 'selected')
        write_json(OUT/f'{phase}-cases.json', cases)
        frame_index = read(OUT/'index'/f'{phase}.json')['frames']
        # Suitable as the input of a downstream place localizer. No labels or graph fields travel in this ledger.
        write_json(OUT/f'{phase}-rankings.json', [{ 'stamp':row['stamp'], 'places':ranking[i].tolist(),
                    'scores':result['selected'][i,ranking[i]].tolist(), 'margin':float(margin[i]),
                    'accepted':bool(margin[i] >= policy['dev_margin_p25']), 'proposals':{
                        name: [int(cameras[name][i,p]) for p in ranking[i,:5]] for name in policy['chosen']}}
                    for i,row in enumerate(frame_index)])
        runs[phase] = {'metrics': values, 'selective': selective, 'diagnostic': diagnosis,
                       'cosplace_pairs_sha256': sha(DATA/f'pairs-{phase}.npz')}
        print(phase, {model:(d['known']['top1'],d['known']['top3'],d['known']['top5']) for model,d in values.items()}, flush=True)
    model_cost = {name:read(OUT/name/'cost.json') for name in policy['models'] if name != BASELINE}
    write_json(OUT/'summary.json', {'policy_sha256': sha(OUT/'policy.json'), 'chosen': policy['chosen'],
                                  'best_single': policy['best_single'], 'cost': model_cost, 'results': runs})


def coverage_policy(m, inputs, fit):
    """Keep the established Top-1 level on development while improving the candidate list."""
    baseline = read(OUT/'policy.json')
    names = [*baseline['models'], 'dino-layout']
    map_distances = graph_distances(m)
    membership = np.asarray(m['camera_places'])
    manifest_path = OUT/'coverage-policy.json'
    if fit:
        value, _ = scores('dev', names, membership)
        truth = labels('dev')
        known = truth['inside']
        baseline_score = metrics(value[BASELINE], truth, map_distances)['known']['top1']
        simulations = []
        for model in names[1:]:
            rgb_rank = reciprocal_rank_features([value[BASELINE], value[model]])
            params = conditional_fit(rgb_rank[known], truth['place'][known])
            measure = metrics(rgb_rank @ params, truth, map_distances)['known']
            simulations.append({'partner': model, 'weights':params.tolist(), 'development':measure})
        admissible = [row for row in simulations if row['development']['top1'] >= baseline_score]
        selected = max(admissible, key=lambda a:(a['development']['top5'],a['development']['top3']), default=None)
        write_json(manifest_path, {'inputs': inputs, 'models': names, 'model_sha256': policy_models(names), 'chosen': selected,
                                   'candidates': simulations, 'baseline_development_top1': baseline_score,
                                   'cosplace_development_sha256': sha(DATA/'pairs-dev.npz')})
        print('coverage',selected,flush=True)
        return
    frozen = read(manifest_path)
    if (frozen['inputs'] != inputs or frozen['model_sha256'] != policy_models(names)
            or frozen['cosplace_development_sha256'] != sha(DATA/'pairs-dev.npz')):
        raise ValueError('Inputs changed after fitting the coverage policy')
    chosen = frozen['chosen']
    selected_parts = [BASELINE, chosen['partner']] if chosen else [BASELINE]
    summary = {}
    for phase in ('eval','graph'):
        current, cameras = scores(phase, names, membership)
        truth = labels(phase)
        rgb = (reciprocal_rank_features([current[n] for n in selected_parts]) @ chosen['weights']
               if chosen else current[BASELINE])
        rankings = rank_places(rgb)
        base = rank_places(current[BASELINE])
        expected = truth['place']
        old_ok = (base[:,:5] == expected[:,None]).any(axis=1)
        new_ok = (rankings[:,:5] == expected[:,None]).any(axis=1)
        agreement = (base[:,0] == rank_places(current[selected_parts[-1]])[:,0]) if chosen else np.zeros(len(base), dtype=bool)
        accepted = np.flatnonzero(truth['inside'] & agreement)
        eligible = np.flatnonzero(truth['inside'])
        margin = percentile_margin(current[BASELINE])
        margin_control = eligible[np.argsort(-margin[eligible], kind='stable')[:len(accepted)]]
        index = read(OUT/'index'/f'{phase}.json')['frames']
        write_json(OUT/f'{phase}-coverage-rankings.json', [{ 'stamp':frame['stamp'], 'places':rankings[i].tolist(),
                   'scores':rgb[i,rankings[i]].tolist(), 'encoder_top1_agreement':bool(agreement[i]),
                   'witnesses':{model:cameras[model][i,rankings[i,:5]].tolist()
                            for model in selected_parts}} for i,frame in enumerate(index)])
        summary[phase] = {'selected':metrics(rgb, truth, map_distances), 'encoder_agreement': {
                              'accepted':len(accepted), 'correct':int((rankings[accepted,0] == expected[accepted]).sum()),
                              'cosplace_margin_at_same_count':int((base[margin_control,0] == expected[margin_control]).sum()),
                              'disagreement_correct':int(((rankings[:,0] == expected) & truth['inside'] & ~agreement).sum())},
                          'dino_layout':metrics(current['dino-layout'], truth, map_distances),
                          'newly_covered_top5':np.flatnonzero(truth['inside'] & new_ok & ~old_ok).tolist(),
                          'lost_from_top5':np.flatnonzero(truth['inside'] & old_ok & ~new_ok).tolist()}
        print(phase,'coverage', summary[phase]['selected']['known'], 'layout',summary[phase]['dino_layout']['known'],flush=True)
    write_json(OUT/'coverage-summary.json', {'policy_sha256':sha(manifest_path),'models':selected_parts,'results':summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit','evaluate','fit-coverage','evaluate-coverage'))
    parser.add_argument('--models', nargs='+', choices=MODELS, help='Choose the available encoders in addition to the cached CosPlace')
    a = parser.parse_args()
    m, inputs = mapping(), known_inputs()
    if a.stage == 'fit':
        if not a.models or len(set(a.models)) != len(a.models):
            parser.error('specify the extracted encoders once in --models')
        choose([BASELINE, *a.models], m, inputs)
    elif a.stage == 'evaluate':
        evaluate(m, inputs)
    else:
        coverage_policy(m, inputs, a.stage == 'fit-coverage')


if __name__ == '__main__':
    main()
