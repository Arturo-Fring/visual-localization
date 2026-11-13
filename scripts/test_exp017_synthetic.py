"""End-to-end EXP-017 test on synthetic data, without downloading MegaLoc."""
import csv
import io
import importlib.util
import tempfile
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np

SCRIPT=Path(__file__).resolve().parents[1] / 'scripts' / 'exp017_megaloc.py'
spec=importlib.util.spec_from_file_location('exp017_megaloc', SCRIPT)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def write_csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def png_bytes(idx):
    pic=Image.new('RGB',(8,8),(idx,0,0))
    b=io.BytesIO();pic.save(b,format='PNG');return b.getvalue()

with tempfile.TemporaryDirectory() as tmp:
    m.ROOT=Path(tmp)
    m.DATA_COLD=m.ROOT/'data/processed'
    m.DATA_LORIS=m.DATA_COLD/'openloris_location_exp013'
    m.OUT=m.ROOT/'results/exp017_megaloc'
    cold_images=m.ROOT/'data/raw/fake_cold';cold_images.mkdir(parents=True)
    ref=[];qry=[]
    cl=['1PO-B','CR-B','PA-B','TL-B']
    for i in range(140):
        clidx=i%4
        fn=f'ref{i}.png';p=cold_images/fn;p.write_bytes(png_bytes(clidx))
        ref.append(dict(filename=fn,path=str(p.relative_to(m.ROOT)),place=cl[clidx],x='0',y='0',angle='0',time=str(i)))
    for i in range(753):
        clidx=i%4
        fn=f'query{i}.png';p=cold_images/fn;p.write_bytes(png_bytes(clidx))
        qry.append(dict(filename=fn,path=str(p.relative_to(m.ROOT)),place=cl[clidx],x='0',y='0',angle='0',time=str(i)))
    write_csv(m.DATA_COLD/'cold_cloudy_exp009/reference.csv',ref)
    write_csv(m.DATA_COLD/'cold_sunny_full/query.csv',qry)
    assert len(m.get_dataset('cold')[0])==140
    locs=[('office' if i%2==0 else 'corridor',i) for i in range(29)]
    ref1=[];ref2=[];ql=[]
    zip_rows={'office':[],'corridor':[]}
    for locid,(scene,i) in enumerate(locs):
        place=f'{scene}/{scene}-{i}'
        count=2 + (503//29) + (1 if locid<(503%29) else 0)
        for j in range(count):
            member=f'{place}/{j:03}.png'
            row=dict(image_id=f'{place}/{j:03}',archive=f'data/raw/openloris_location/{scene}.zip',member=member,place=place,scene=scene,crc32='0',bytes='80')
            zip_rows[scene].append((member,png_bytes(locid)))
            if j==0:ref1.append(row)
            if j<=1:ref2.append(row)
            if j>1:ql.append(row)
    assert len(ref1)==29 and len(ref2)==58 and len(ql)==503
    for scene,entries in zip_rows.items():
        path=m.ROOT/f'data/raw/openloris_location/{scene}.zip';path.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for member,data in entries:z.writestr(member,data)
    write_csv(m.DATA_LORIS/'reference_1.csv',ref1)
    write_csv(m.DATA_LORIS/'reference_2.csv',ref2)
    write_csv(m.DATA_LORIS/'query.csv',ql)
    assert len(m.get_dataset('openloris')[2])==503
    def fake_network(device):
        def encode(im):
            color=im.convert('RGB').getpixel((0,0))[0]
            output=np.zeros(m.MODEL_DIM,dtype=np.float32)
            output[color]=1.0
            return output
        return object(),encode
    m.load_network=fake_network
    for dataset in ['cold','openloris']:
        stats=m.run_one(dataset,'cpu',False)
        print(dataset, [(s['config'],s['accuracy'],s['macro_f1']) for s in stats])
        assert all(abs(s['accuracy']-1.0)<1e-9 for s in stats),stats
        cache=m.OUT/dataset/'embeddings.npz'
        with np.load(cache,allow_pickle=False) as n:
            assert n['vectors'].shape[1]==8448
        # second run reuses cache, without calling the model
        m.load_network=lambda device: (_ for _ in ()).throw(AssertionError('Should load from cache'))
        cached=m.run_one(dataset,'cpu',False)
        assert all(s['feature_source']=='cache' for s in cached)
        m.load_network=fake_network
    print('PASS: COLD+OpenLORIS, 3 evaluations, cache read/write, predictions, NPZ, confusion.')
