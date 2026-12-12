"""Матрицы обследованных узлов с отдельной геометрической и RGB-оценкой."""
import argparse
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from lab_rerun_dust2_topology import ROOT, observations, read
from uirs.research.lab import hash_file, write_json
from uirs.research.rgbd import backproject_pixels

VOXELS = (.10,.18,.30)
RANGES = (5.,10.,15.)


def cloud_frame(row, cal):
    """Вернуть XYZ в системе симулятора и исходный цвет из RGB-D."""
    _,rgb,transform,depth = row
    v,u = np.mgrid[1:depth.shape[0]:3,1:depth.shape[1]:3]
    uv = np.column_stack((u.ravel(),v.ravel()))
    xyz,valid = backproject_pixels(uv,depth,cal["K"])
    with Image.open(rgb) as image:
        pixels = np.asarray(image.convert("RGB"))
    return (xyz @ transform[:3,:3].T + transform[:3,3]).astype(np.float32),xyz[:,2],pixels[v.ravel()[valid],u.ravel()[valid]]


def packed(xyz,size):
    """Закодировать мировые воксели без коллизий в диапазоне сцены."""
    cells = np.floor(xyz/size).astype(np.int64)
    if np.any((cells < -8192)|(cells >=8192)):
        raise ValueError("Разрядность кода вокселя недостаточна")
    cells += 8192
    return (cells[:,0] << 28)|(cells[:,1] << 14)|cells[:,2]


def matrix(arrays):
    """Сравнить наблюдаемые мировые поверхности индексом Жаккара."""
    n = len(arrays)
    out = np.full((n,n),np.nan)
    for i,a in enumerate(arrays):
        if len(a):
            out[i,i]=1
        for j in range(i):
            b=arrays[j]
            if len(a) and len(b):
                common = len(np.intersect1d(a,b,assume_unique=True))
                out[i,j]=out[j,i]=common/(len(a)+len(b)-common)
    return out


def interesting(ids,distance,visual,overlap,physical):
    """Выбрать близкие различные, дальние похожие и совместно видимые пары."""
    rows = []
    for i,j in combinations(range(len(ids)),2):
        rows.append({"nodes":[ids[i],ids[j]],"distance_m":float(distance[i,j]),
                     "visual":float(visual[i,j]),"overlap":float(overlap[i,j]) if np.isfinite(overlap[i,j]) else None,
                     "physical_edge":tuple(sorted((ids[i],ids[j]))) in physical})
    return {
        "near_different": sorted((r for r in rows if r["distance_m"]<=10),key=lambda r:r["visual"])[:4],
        "far_similar": sorted((r for r in rows if r["distance_m"]>=35),key=lambda r:-r["visual"])[:4],
        "common_surfaces": sorted((r for r in rows if r["overlap"] is not None),key=lambda r:-r["overlap"])[:4],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey",type=Path,default=ROOT/".lab/dust2/global-survey")
    parser.add_argument("--descriptors",type=Path,default=ROOT/".lab/dust2/global-descriptors")
    parser.add_argument("--output",type=Path,default=ROOT/".lab/dust2/global-survey-analysis")
    args = parser.parse_args()
    survey = read(args.survey/"simulation"/"survey.json")
    cal = read(args.survey/"sensor"/"camera.json")
    ids = list(survey["nodes"])
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    descriptor_model = read(args.descriptors/"model.json")
    index = {role:read(args.descriptors/f"{role}.json") for role in ("reference","query")}
    features = {role:np.load(args.descriptors/f"{role}.npy",allow_pickle=False) for role in index}
    checks = {role:read(args.survey/"simulation"/f"{role}_checks.json") for role in index}
    data, vectors, counts = [], [], {}
    for ident,row in survey["observations"].items():
        role,indices = row["role"],row["indices"]
        rows = observations(args.survey,role,indices,cal)
        if [r[0] for r in rows] != [index[role]["ids"][i] for i in indices]:
            raise ValueError("RGB-D и дескрипторы не совпадают по ID")
        sensor_index = args.survey/"sensor"/f"{role}.json"
        if index[role]["input_sha256"]!=hash_file(sensor_index):
            raise ValueError("Изменился исходный RGB-манифест")
        vectors.append(features[role][indices])
        valid = [r for r,i in zip(rows,indices) if checks[role][i]["depth_ray_check"]["passed"]]
        counts[ident] = {"rgb":len(rows),"depth":len(valid),
                         "flagged":[r[0] for r,i in zip(rows,indices) if not checks[role][i]["depth_ray_check"]["passed"]]}
        triples = [cloud_frame(r,cal) for r in valid]
        data.append(tuple(np.concatenate(columns) for columns in zip(*triples)) if triples else
                    (np.empty((0,3)),np.empty(0),np.empty((0,3),dtype=np.uint8)))
    visual = np.eye(len(ids))
    best_views = np.zeros((len(ids),len(ids),2),dtype=int)
    for i,j in combinations(range(len(ids)),2):
        scores = vectors[i]@vectors[j].T
        x,y = np.unravel_index(scores.argmax(),scores.shape)
        visual[i,j]=visual[j,i]=(scores.max(axis=0).mean()+scores.max(axis=1).mean())/2
        best_views[i,j],best_views[j,i] = (x,y),(y,x)
    positions = np.asarray([n["xyz_m"] for n in survey["nodes"].values()])
    distance = np.linalg.norm(positions[:,None]-positions[None,:],axis=2)
    matrices = {f"v{v:.2f}_r{int(r)}":matrix([np.unique(packed(p[z<=r],v)) for p,z,_ in data])
                for v in VOXELS for r in RANGES}
    base = matrices["v0.18_r15"]
    mask = np.triu(np.isfinite(base),1)
    sensitivity = {}
    for key,m in matrices.items():
        delta = abs(m[mask]-base[mask])
        sensitivity[key] = {"pairs_positive":int((m[mask]>0).sum()),
                            "median_jaccard":float(np.median(m[mask])) if mask.any() else None,
                            "median_abs_delta":float(np.median(delta)) if len(delta) else None,
                            "max_abs_delta":float(delta.max()) if len(delta) else None}
    physical = {tuple(sorted(e["ends"])) for e in survey["edges"]}
    pairs = interesting(ids,distance,visual,base,physical)
    edge_mask = np.array([[tuple(sorted((a,b))) in physical for b in ids] for a in ids])
    comparison = {}
    for kind,subset in (("physical",mask&edge_mask),("other",mask&~edge_mask)):
        comparison[kind] = {"pairs":int(subset.sum()),
                            "median_distance_m":float(np.median(distance[subset])) if subset.any() else None,
                            "median_visual":float(np.median(visual[subset])) if subset.any() else None,
                            "median_overlap":float(np.median(base[subset])) if subset.any() else None,
                            "geometry_positive":int((base[subset]>0).sum())}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"analysis"
        stage.mkdir()
        for ident,(p,z,c) in zip(ids,data):
            nearby = (z<=8)&(np.linalg.norm(p-np.asarray(survey["nodes"][ident]["xyz_m"]),axis=1)<=8)
            xy,colors = p[nearby],c[nearby]
            _,ii = np.unique(packed(xy,.065),return_index=True)
            np.savez_compressed(stage/f"{ident}.npz",xyz=xy[ii],rgb=colors[ii],
                                keys_geometry=np.unique(packed(p,.18)))
        np.savez_compressed(stage/"matrices.npz",distance=distance,visual=visual,best_views=best_views,**matrices)
        write_json(stage/"summary.json",{"ids":ids,"counts":counts,"sensitivity":sensitivity,"pairs":pairs,
                   "edge_comparison":comparison,"descriptor_model":descriptor_model,"voxels_m":VOXELS,"depth_ranges_m":RANGES})
        stage.rename(output)
    print(f"Узлов: {len(ids)}, пар: {len(ids)*(len(ids)-1)//2}",flush=True)


if __name__=="__main__":
    main()
