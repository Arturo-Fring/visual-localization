#!/usr/bin/env python3
"""Сквозной Small House: новая RGB-D карта, RGB query и проверенный физический путь."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from uirs.research.lab import write_json,hash_file
from uirs.research.layered_map import LayeredMap,write_reference_observations
from uirs.workflows.sequence_localization import reference_visual_graph,node_scores


from scripts.lab_replay_layered_map import load_descriptors, validation_rejection_threshold
from uirs.workflows.recognized_route import recognized_route


def run(goal: str = "kitchen") -> dict:
    """Использовать GT только для authoring и после сохранения RGB-предсказаний."""
    dataset=ROOT/'.lab/revision/house-dataset'
    features=ROOT/'.lab/revision/house-features'
    out=ROOT/'.lab/revision/house-e2e';out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'.lab/datasets/house-sequences-v1/map.json'
    old=json.loads(source.read_text())
    proof_path=ROOT/'configs/scenarios/house-route-certificate.json'
    proof=json.loads(proof_path.read_text())
    for path,sha in proof['source_hashes'].items():
        if hash_file(Path(path)) != sha: raise ValueError('Изменилась геометрия физического сертификата')
    nodes=[a['id'] for a in old['areas']]
    reference=json.loads((dataset/'reference.json').read_text())['frames']
    labels=[]
    for frame in reference:
        truth=json.loads((dataset/'reference-capture/evaluation'/(frame['id']+'.json')).read_text())
        x,y=truth['actual_xyz_rpy'][:2]
        areas=[a['id'] for a in old['areas'] if a['bounds_xy'][0] <= x < a['bounds_xy'][2]
               and a['bounds_xy'][1] <= y < a['bounds_xy'][3]]
        if len(areas)!=1:raise ValueError('Неоднозначная область reference')
        labels.append({'id':frame['id'],'place':areas[0]})
    vectors=np.load(features/'reference.npy')
    visual=reference_visual_graph(vectors,[r['place'] for r in labels],nodes,.9)
    write_json(out/'places.json',{'areas':old['areas']})
    write_json(out/'physical.json',{'physical_edges':old['physical_edges']})
    write_json(out/'visual.json',{'nodes':nodes,'visual_adjacency':visual.tolist()})
    write_reference_observations(reference,labels,out/'observations.json')
    files=['places.json','physical.json','visual.json','observations.json']
    write_json(out/'map.json',{'schema_version':2,'layers':{'places':'places.json',
               'physical':'physical.json','observations':'observations.json',
               'visual_graphs':{'eigenplaces':'visual.json'}},'default_visual_graph':'eigenplaces',
               'layer_sha256':{f:hash_file(out/f) for f in files},
               'provenance':{'physical_source_sha256':hash_file(source),
                             'query_GT_used_for_map':False}})
    model=LayeredMap.load(out/'map.json')
    queries=json.loads((dataset/'query.json').read_text())['frames']
    query=np.load(features/'query.npy')
    scores=node_scores(query@vectors.T,[r['place'] for r in labels],nodes)
    sequence_dir = ROOT / ".lab/datasets/house-sequences-v1"
    val_frames, val = load_descriptors(sequence_dir, ROOT / ".lab/features/house-sequences-v1/eigenplaces", "validation")
    val_truth = json.loads((sequence_dir / "evaluation/validation.json").read_text())["labels"]
    if [r["id"] for r in val_truth] != [r["id"] for r in val_frames]:
        raise ValueError("Нарушен порядок validation")
    threshold = validation_rejection_threshold(val, vectors, [r["place"] for r in labels],
                                               nodes, [r["place"] in nodes for r in val_truth])
    predicted = [nodes[int(row.argmax())] if row.max() >= threshold else "unknown" for row in scores]
    graph = model.physical_graph
    routes = [{"id": frame["id"], **recognized_route(graph, start, goal)}
              for frame, start in zip(queries, predicted)]
    write_json(out/"routes.json", routes)
    write_json(out/'predictions.json',{'ids':[r['id'] for r in queries],'places':predicted,
                                     'query_pose_or_depth_used':False})
    # Только после фиксированных предсказаний читается оценочная query-поза.
    expected=[]
    for row in queries:
        truth=json.loads((dataset/'query-capture/evaluation'/(row['id']+'.json')).read_text())
        x,y=truth['actual_xyz_rpy'][:2]
        areas=[a['id'] for a in old['areas'] if a['bounds_xy'][0] <= x < a['bounds_xy'][2]
               and a['bounds_xy'][1] <= y < a['bounds_xy'][3]]
        if len(areas)!=1:raise ValueError('Неоднозначная область query')
        expected.append(areas[0])
    result={'map':str(out/'map.json'),'reference_count':len(reference),'query_count':len(query),
            'correct':sum(a==b for a,b in zip(predicted,expected)),
            'nodes':nodes,'physical_edges':len(model.physical_edges),
            'visual_edges':int((visual>0).sum()//2),
            'routes':routes,'threshold':threshold,
            'source_geometry_hashes_checked':len(proof['source_hashes']),
            'pose_source_for_map':'explicit reference GT authoring',
            'query_GT_used_for_inference':False,
            'motion_control_uses_GT':'simulation validation only, not visual localization'}
    checkpoint=json.loads((ROOT/'.lab/queue/revision-house-route-control/checkpoint.json').read_text())
    result['new_robot_run_status']=checkpoint['status']
    if checkpoint['status']=='passed':
        capture=Path(checkpoint['attempt'])/'capture'
        status=json.loads((capture/'status.json').read_text())
        result['new_robot_capture']=str(capture)
        result['new_robot_route_completed']=status.get('route_completed',False)
        result['waypoints']=json.loads((capture/'waypoint-checkpoint.json').read_text())
        samples=json.loads((capture/'motion-evaluation-only.json').read_text())
        points=np.array(proof['routes']['reference']['waypoints'])
        deviations=[]
        for s in samples:
            index=s['segment'];a=points[index-1,:2];b=points[index,:2];d=b-a
            u=np.clip((np.array([s['x'],s['y']])-a)@d/(d@d),0,1) if d@d else 0
            deviations.append(float(np.linalg.norm(np.array([s['x'],s['y']])-a-u*d)))
        result['max_cross_track_error_m']=max(deviations)
    write_json(out/'result.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", default="kitchen")
    print(json.dumps(run(parser.parse_args().goal), indent=2))
