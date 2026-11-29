#!/usr/bin/env python3
"""Deterministic functional checks, explicitly synthetic; no scientific accuracy claim."""
from __future__ import annotations
import argparse
from importlib import metadata
import json
from pathlib import Path
import time


def smoke(output: Path) -> dict:
    import numpy as np
    import networkx as nx
    import faiss
    import open3d as o3d
    import pycolmap
    from evo.core.trajectory import PoseTrajectory3D
    from evo.core.metrics import APE, PoseRelation, StatisticsType
    output.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(42)
    report = {'input_kind':'synthetic unit-scale geometry; NOT Gazebo accuracy', 'seed':42,
              'versions':{p:metadata.version(p) for p in ('numpy','pycolmap','open3d','evo','networkx','faiss-cpu')}}
    start = time.monotonic()
    graph = nx.Graph()
    graph.add_weighted_edges_from([('a','b',1),('b','c',2),('a','c',10)])
    assert nx.shortest_path(graph,'a','c',weight='weight') == ['a','b','c']
    report['networkx'] = {'status':'smoke_passed','path':['a','b','c'],'cost':3}
    vectors = rng.normal(size=(32,16)).astype('float32')
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(16)
    index.add(vectors)
    scores, found = index.search(vectors,1)
    assert np.array_equal(found[:,0],np.arange(32))
    faiss.write_index(index,str(output/'retrieval.faiss'))
    report['faiss-cpu'] = {'status':'smoke_passed','exact_self_retrieval':32}
    points = rng.uniform(-1,1,(100,3))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    assert o3d.io.write_point_cloud(str(output/'points.ply'),cloud)
    restored = o3d.io.read_point_cloud(str(output/'points.ply'))
    np.testing.assert_allclose(np.asarray(restored.points),points)
    report['open3d'] = {'status':'smoke_passed','roundtrip_points':100}
    xyz = np.c_[np.arange(5),np.zeros((5,2))]
    quat = np.tile([1.,0.,0.,0.],(5,1))
    truth = PoseTrajectory3D(positions_xyz=xyz,orientations_quat_wxyz=quat,timestamps=np.arange(5))
    estimate = PoseTrajectory3D(positions_xyz=xyz+[.1,0,0],orientations_quat_wxyz=quat,timestamps=np.arange(5))
    metric = APE(PoseRelation.translation_part)
    metric.process_data((truth,estimate))
    rmse = metric.get_statistic(StatisticsType.rmse)
    assert abs(rmse-.1) < 1e-10
    report['evo'] = {'status':'smoke_passed','known_translation_rmse_m':rmse,'alignment':'none'}
    camera = pycolmap.Camera(model='PINHOLE',width=640,height=480,params=[500,500,320,240])
    points[:,2] += 4
    pixels = points[:,:2]/points[:,2,None]*500+[320,240]
    pose = pycolmap.estimate_and_refine_absolute_pose(pixels,points,camera)
    assert pose is not None and pose['num_inliers'] == 100
    np.testing.assert_allclose(pose['cam_from_world'].translation,0,atol=1e-6)
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_frames_per_rig, options.num_points3D = 1,3,30
    pycolmap.set_random_seed(42)
    reconstruction = pycolmap.synthesize_dataset(options)
    model = output/'colmap-synthetic'
    model.mkdir()
    reconstruction.write(str(model))
    restored_model = pycolmap.Reconstruction(str(model))
    assert restored_model.num_reg_images() == 3 and restored_model.num_points3D() == 30
    report['pycolmap'] = {'status':'smoke_passed','pose_inliers':100,
                         'synthetic_reconstruction_cameras':3,'synthetic_reconstruction_points':30,
                         'has_cuda':pycolmap.has_cuda}
    report['elapsed_wall_s'] = time.monotonic()-start
    (output/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(smoke(args.output),indent=2))


if __name__ == '__main__':
    main()
