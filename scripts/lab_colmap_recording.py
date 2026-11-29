#!/usr/bin/env python3
"""Small CPU SfM trial on existing RGB and K; no ground truth enters reconstruction."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uirs.research.lab import hash_file, write_json


def main() -> None:
    import pycolmap
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    with (args.session/'derived/frames.csv').open() as stream:
        frames = list(csv.DictReader(stream))
    if len(frames) < 8:
        raise ValueError('Need at least eight frames')
    selected = [frames[round(i*(len(frames)-1)/7)] for i in range(8)]
    image_dir = args.output/'images'
    image_dir.mkdir(parents=True,exist_ok=False)
    inputs = []
    for i,row in enumerate(selected):
        source = (args.session/row['image_path']).resolve()
        alias = image_dir/('%03d.png'%i)
        alias.symlink_to(source)
        inputs.append({'path':str(source),'sha256':hash_file(source),'stamp':row['stamp'],'alias':alias.name})
    info = json.loads((args.session/'derived/camera_info.json').read_text())
    k = info['K']
    write_json(args.output/'inputs.json',{'frames':inputs,'calibration':info,'GT_input':False,
               'selection':'8 uniformly spaced timestamps, fixed before reconstruction','seed':42})
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = 'PINHOLE'
    reader.camera_params = ','.join(str(x) for x in (k[0],k[4],k[2],k[5]))
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 2
    extraction.max_image_size = 640
    extraction.sift.max_num_features = 2048
    database = str(args.output/'database.db')
    pycolmap.extract_features(database,str(image_dir),camera_mode=pycolmap.CameraMode.SINGLE,
                             camera_model='PINHOLE',reader_options=reader,
                             extraction_options=extraction,device=pycolmap.Device.cpu)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 2
    pycolmap.match_exhaustive(database,matching_options=matching,device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = 2
    options.random_seed = 42
    options.min_model_size = 3
    options.max_runtime_seconds = 60
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    models_path = args.output/'models'
    models_path.mkdir()
    models = pycolmap.incremental_mapping(database,str(image_dir),str(models_path),options=options)
    with sqlite3.connect(database) as db:
        counts = db.execute('SELECT image_id,rows FROM keypoints').fetchall()
        pairs = db.execute('SELECT count(*) FROM two_view_geometries WHERE rows>0').fetchone()[0]
    report = {'pycolmap':pycolmap.__version__,'input_frames':8,'keypoints':counts,
              'verified_pairs':pairs,'models':[{'id':i,'registered_images':m.num_reg_images(),
               'points3D':m.num_points3D()} for i,m in models.items()],
              'status':'reconstructed' if models else 'no_reconstruction',
              'GT_input':False,'note':'Tool execution is separate from scene suitability; no pose accuracy measured.'}
    write_json(args.output/'result.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
