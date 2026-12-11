#!/usr/bin/env python3
"""Rerank physical places with cached XFeat, using only query and reference RGB."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from lab_bookstore_vpr import DATA, OUT, ROOT, mapping, read, sha, write_json
from uirs.methods.place_ranking import rank_places

LOCAL = OUT / 'local-rgb'
QUERIES = ('dev', 'eval', 'graph')
PLACES = 5
KPTS = 512
COSSIM = .82  # Upstream sparse XFeat mutual-match default.
EPIPOLAR_PX = 1.5
FEATURES = ('matches', 'epipolar', 'epipolar_breadth', 'distinctive_epipolar')


def prepare():
    """Choose candidate coverage on development, with a fixed two-reference budget per place."""
    from lab_bookstore_rank_vpr import combine, known_inputs, scores

    m = mapping()
    known_inputs()
    policy = read(OUT/'policy.json')
    best = max(policy['dev'], key=lambda trial: (trial['scores']['known']['top5'],
              trial['scores']['known']['top3'], -len(trial['models'])))
    members = np.asarray(m['camera_places'])
    hashes = {}
    for phase in QUERIES:
        matrices, witness = scores(phase, best['models'], members)
        visual = combine(matrices, best['models'])
        places = rank_places(visual)[:,:PLACES]
        # One witness per model over the same list of physical places. Repeated witnesses are solved once.
        keys = np.stack([np.take_along_axis(witness[name], places, axis=1) for name in best['models']], axis=2)
        path = LOCAL/f'{phase}-proposals.npz'
        np.savez_compressed(path, visual=visual, places=places, references=keys, membership=members)
        hashes[phase] = sha(path)
    write_json(LOCAL/'shortlist.json', {'sources': best['models'], 'inputs': policy['inputs'], 'proposal_sha256': hashes,
                                        'global_policy_sha256': sha(OUT/'policy.json'), 'dev_top5': best['scores']['known']['top5'],
                                        'places_per_query': PLACES, 'maximum_views_per_place': len(best['models'])})
    print('shortlist', best['models'], best['scores']['known']['top5'], flush=True)


def local_features(index, model, phase):
    import cv2

    for item in read(index/f'{phase}.json')['frames']:
        path = Path(item['rgb'])
        if sha(path) != item['rgb_sha256']:
            raise ValueError(f'RGB changed at {path}')
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        row = model.detectAndCompute(rgb)[0]
        yield row['keypoints'].cpu().numpy(), row['descriptors']


def evidence_for_query(qxy, qdesc, refs, proposed, member, device):
    """Score mutual RGB matches, then screen them with the image-only epipolar model."""
    import cv2
    import torch

    ids = np.unique(proposed)
    result = np.zeros((len(member), len(FEATURES)), dtype=np.float32)
    if len(qxy) == 0:
        return result, 0
    max_rows = max(len(refs[i][0]) for i in ids)
    if not max_rows:
        return result, 0
    index = torch.arange(len(qxy), device=device)
    desc = torch.zeros((len(ids), max_rows, 64), device=device)
    count = torch.as_tensor([len(refs[i][0]) for i in ids], device=device)
    for j,i in enumerate(ids):
        desc[j,:len(refs[i][0])] = refs[i][1]
    similarity = (qdesc[None] @ desc.transpose(1,2)).masked_fill(
        torch.arange(max_rows, device=device)[None,None] >= count[:,None,None], -2.)
    values, to_reference = similarity.max(dim=2)
    to_query = similarity.argmax(dim=1)
    matches = (((to_query.gather(1,to_reference) == index) & (values >= COSSIM))).cpu().numpy()
    reference_index = to_reference.cpu().numpy()
    # Count distinct shortlisted places that recognize a keypoint, regardless of how many cameras they contain.
    unique_places = np.unique(member[ids])
    frequency = sum(matches[member[ids] == p].any(axis=0).astype(int) for p in unique_places)
    rarity = np.log((1. + len(unique_places)) / (1. + frequency))
    degenerate = 0
    for j, i in enumerate(ids):
        idx = np.flatnonzero(matches[j])
        result[i,0] = len(idx)
        if len(idx) < 8:
            continue
        first = qxy[idx]
        second = refs[i][0][reference_index[j,idx]]
        try:
            _, mask = cv2.findFundamentalMat(first, second, cv2.USAC_MAGSAC, EPIPOLAR_PX, .999, 1000)
        except cv2.error as exc:
            if exc.func != 'setModelParameters' or '!model.empty()' not in exc.err:
                raise
            degenerate += 1
            continue
        if mask is None or mask.size != len(idx):
            continue
        verified = mask.ravel().astype(bool)
        occupied = np.floor(first[verified] / np.array([80.,80.])).astype(int)
        result[i,1:] = verified.sum(), len(np.unique(occupied,axis=0)), rarity[idx[verified]].sum()
    return result, degenerate


def extract():
    import cv2
    import torch

    spec = read(ROOT/'.lab/xfeat-assets.json')
    weight = Path(spec['weight'])
    if sha(weight) != spec['sha256']:
        raise ValueError('XFeat checkpoint changed')
    setup = read(LOCAL/'shortlist.json')
    source = ROOT/'.lab/sources/XFeat'
    identity = {'shortlist_sha256': sha(LOCAL/'shortlist.json'), 'model_sha256': spec['sha256'],
                'source_sha256': sha(source/'modules/xfeat.py'), 'keypoints': KPTS,
                'mutual_cosine': COSSIM, 'epipolar_px': EPIPOLAR_PX, 'calculation_sha256': sha(Path(__file__))}
    sys.path.insert(0,str(source))
    from modules.xfeat import XFeat
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    torch.set_num_threads(2)
    model = XFeat(torch.load(weight, map_location='cpu',weights_only=True), top_k=KPTS)
    gpu = model.dev
    refs = None
    cost = {}
    for phase in QUERIES:
        proposals = LOCAL/f'{phase}-proposals.npz'
        if sha(proposals) != setup['proposal_sha256'][phase]:
            raise ValueError('Shortlist changed after development selection')
        output = LOCAL/f'{phase}-local.npz'
        metadata = LOCAL/f'{phase}-local.json'
        if output.exists() and metadata.exists():
            saved = read(metadata)
            if saved['inputs'] != identity or saved['data_sha256'] != sha(output):
                raise ValueError(f'{phase}: cached local experiment has different inputs')
            cost[phase] = saved['cost']
            continue
        started = time.monotonic()
        if refs is None:
            refs = list(local_features(OUT/'index', model, 'reference'))
        all_values, failures = [], 0
        with np.load(proposals) as bank:
            member, proposed = bank['membership'], bank['references']
        for (qxy,qdesc), pair in zip(local_features(OUT/'index',model,phase),proposed,strict=True):
            row, degenerate = evidence_for_query(qxy, qdesc, refs, pair, member, gpu)
            all_values.append(row)
            failures += degenerate
        np.savez_compressed(output, values=np.stack(all_values))
        cost[phase] = {'seconds':time.monotonic()-started, 'frames':len(all_values),
                       'unique_pairs': sum(len(np.unique(row)) for row in proposed),
                       'epipolar_solver_degenerate': failures,
                       'peak_cuda_mib': float(torch.cuda.max_memory_allocated() / 2**20) if gpu.type == 'cuda' else None}
        write_json(metadata, {'inputs':identity,'data_sha256':sha(output),'cost':cost[phase]})
        print(phase,cost[phase],flush=True)
    write_json(LOCAL/'cost.json', {'device':str(gpu),'cost':cost})


def evidence(phase):
    with np.load(LOCAL/f'{phase}-proposals.npz') as proposed, np.load(LOCAL/f'{phase}-local.npz') as local:
        visible, keys, visual = proposed['places'], proposed['references'], proposed['visual']
        vote = np.log1p(local['values'][np.arange(len(keys))[:,None,None],keys].max(axis=2))
    local_candidates = np.zeros((*visual.shape, len(FEATURES)))
    local_candidates[np.arange(len(visible))[:,None],visible] = vote
    return {'rgb': visual[...,None], 'rgb_matches': np.dstack((visual,local_candidates[:,:,0])),
            'rgb_epipolar': np.dstack((visual, local_candidates[:,:,1])),
            'rgb_distinctive': np.dstack((visual,local_candidates[:,:,1:]))}, visible


def evaluate(fit):
    from lab_bookstore_rank_vpr import graph_distances, labels, metrics
    from uirs.methods.place_evidence import conditional_fit

    m = mapping()
    dist = graph_distances(m)
    freeze_path = LOCAL/'rerank-policy.json'
    if fit:
        data, _ = evidence('dev')
        truth = labels('dev')
        mask = truth['inside']
        fitted = {name:conditional_fit(x[mask],truth['place'][mask]).tolist() for name,x in data.items()}
        development = {name:metrics(x @ fitted[name],truth,dist) for name,x in data.items()}
        chosen = max(development,key=lambda name:(development[name]['known']['top1'],development[name]['known']['top3']))
        write_json(freeze_path, {'shortlist_sha256':sha(LOCAL/'shortlist.json'),'dev_sha256':sha(LOCAL/'dev-local.npz'),
                                 'fitted':fitted,'development':development,'chosen':chosen})
        print('dev rerank',chosen,{n:s['known']['top1'] for n,s in development.items()},flush=True)
        return
    frozen = read(freeze_path)
    if sha(LOCAL/'shortlist.json') != frozen['shortlist_sha256'] or sha(LOCAL/'dev-local.npz') != frozen['dev_sha256']:
        raise ValueError('Evidence changed after fitting')
    chosen = frozen['chosen']
    results = {}
    for phase in ('eval','graph'):
        data, visible = evidence(phase)
        gt = labels(phase)
        all_scores = {key:x @ frozen['fitted'][key] for key,x in data.items()}
        metrics_by_variant = {key:metrics(score,gt,dist) for key,score in all_scores.items()}
        order = rank_places(all_scores[chosen])
        original = rank_places(data['rgb'][...,0])
        p = gt['place']
        frames = read(OUT/'index'/f'{phase}.json')['frames']
        write_json(LOCAL/f'{phase}-rankings.json', [{ 'stamp':frame['stamp'], 'places':order[i].tolist(),
                    'scores':all_scores[chosen][i,order[i]].tolist(), 'checked_places':visible[i].tolist()}
                    for i,frame in enumerate(frames)])
        cases = []
        for i in np.flatnonzero((original[:,0] != order[:,0]) & gt['inside']):
            cases.append({'frame':int(i),'stamp':frames[i]['stamp'],'time_s':(frames[i]['stamp']-frames[0]['stamp'])*1e-9,
                          'truth':int(p[i]),'before':int(original[i,0]),'after':int(order[i,0]),'interior':bool(gt['interior'][i]),
                          'case':'repair' if order[i,0]==p[i] else 'harm' if original[i,0]==p[i] else 'changed_wrong'})
        results[phase] = {'metrics':metrics_by_variant, 'rerank_changes':cases, 'local_sha256':sha(LOCAL/f'{phase}-local.npz')}
        print(phase,{n:(s['known']['top1'],s['known']['top3'],s['known']['top5']) for n,s in metrics_by_variant.items()},flush=True)
    write_json(LOCAL/'summary.json', {'policy_sha256':sha(freeze_path),'chosen':chosen,'results':results,'cost':read(LOCAL/'cost.json')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare','extract','fit','evaluate'))
    a = p.parse_args()
    LOCAL.mkdir(exist_ok=True,parents=True)
    if a.stage == 'prepare':
        prepare()
    elif a.stage == 'extract':
        extract()
    else:
        evaluate(a.stage=='fit')


if __name__ == '__main__':
    main()
