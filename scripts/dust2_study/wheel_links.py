"""Probe short connections between separated groups in small local crops."""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.extend(os.environ.get("PYTHONPATH","").split(":"))
from wheel import rf, OUT, LAB, bpy, Matrix, np, support, segment, ceil, LIMIT
from collections import Counter
from combine import Network, labels


def test(a,b,world,visible,trees):
    count=ceil(np.linalg.norm((b-a)[:2])/.065)
    path=[]
    for x,y,z in np.linspace(a,b,count+1):
        p,reason=support(x,y,z,world,visible)
        if not reason and path:
            reason=segment(prev,p,trees)
        if reason:
            return None,reason
        path.append(p[:3])
        prev=p
    if max(abs(path[0][2]-a[2]),abs(path[-1][2]-b[2]))>.001:
        return None,"endpoint"
    return path,None


def main():
    data=rf.read(OUT/"wheel.json")
    source,groups,_,_,props=rf.audit_assets(LAB.parent/"assets/dust2")
    assert data["scene_sha256"]==source["sha256"]["dust2_layers.blend"]
    physical,_=rf.classify(bpy.data.collections["COLLISION"].objects,groups)
    transform=np.eye(4)
    transform[:3,:3]=rf.GLTF_TO_WORLD@rf.SOURCE_TO_GLTF@rf.GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world,np.eye(4),atol=1e-6):
            obj.matrix_world=Matrix(transform)
        elif not np.allclose(obj.matrix_world,transform,atol=1e-6):
            raise ValueError(obj.name)
    visual=[o for o in bpy.data.collections["VISUAL"].objects if o.type=="MESH"]
    for center,radius in [([8,-14,0],5),([55,7,-3],6),([67,-32,2.4],7),([45,-12,1],5)]:
        net=Network(data)
        group=labels(net)
        crop=np.array([np.array(center)-radius-1,np.array(center)+radius+1])
        world=rf.tree(rf.mesh_layer(physical,crop))
        visible=rf.tree(rf.mesh_layer(visual,crop))
        trees=[("physical",world),("visual",visible)]+[("entity",rf.tree(layer)) for layer in props]
        keys=[k for k,p in net.positions.items() if np.linalg.norm(p-center)<radius]
        pairs=[]
        for a in keys:
            for b in keys:
                if a>=b or group[a]==group[b]:
                    continue
                delta=net.positions[a]-net.positions[b]
                d=np.linalg.norm(delta[:2])
                if .95<d<4 and abs(delta[2])<LIMIT*d:
                    pairs.append((d,a,b))
        reasons=Counter()
        for d,a,b in sorted(pairs):
            if group[a]==group[b]:
                continue
            path,reason=test(net.positions[a],net.positions[b],world,visible,trees)
            if reason:
                reasons[reason]+=1
            else:
                print("link",a,b,d,flush=True)
                data["edges"].append(dict(ends=[a,b],xyz=path,local=True))
                group=labels(Network(data))
        print(center,reasons,flush=True)
    rf.write_json(OUT/"wheel-linked.json",data)


if __name__=="__main__":
    main()
