"""Выделить длинные проезды и проверить обходы при локальном перекрытии."""
from paths import BASE, DATA, HERE, OUT, LAB
from combine import Network, labels, read, write_json
import numpy as np


def join(net, ids):
    return np.concatenate([net.positions[ids[0]][None], *(
        net.edges[a,b][1:] for a,b in zip(ids,ids[1:]))])


def blocked_graph(grid, center, radius):
    # Отбрасываем хорду целиком даже при касании между двумя пробами.
    rows=[]
    for edge in grid["edges"]:
        xyz=np.asarray(edge["xyz"])
        if np.linalg.norm(xyz[0]-center)>radius+np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum():
            rows.append(edge)
            continue
        v=np.diff(xyz,axis=0)
        t=np.clip(((center-xyz[:-1])*v).sum(1)/np.maximum((v*v).sum(1),1e-12),0,1)
        if np.linalg.norm(xyz[:-1]+t[:,None]*v-center,axis=1).min()>radius:
            rows.append(edge)
    return Network(dict(vertices=grid["vertices"],edges=rows))


def detours(old, new, windows):
    """Искать обходы на одинаковых концах при исключении одной зоны в обеих сетях."""
    before,after=Network(old),Network(new)
    found=[]
    for window in windows:
        lo,hi=np.asarray(window["xy"])
        candidates=[k for k,p in before.positions.items() if np.all(lo<p[:2]) and np.all(p[:2]<hi)
                    and len(before.adj[k])>=2 and window["z"][0]<=p[2]<=window["z"][1]]
        candidates.sort(key=lambda k:np.linalg.norm(before.positions[k][:2]-(lo+hi)/2))
        for key in candidates[::max(1,len(candidates)//12)][:12]:
            center=before.positions[key]
            near=[k for k in before.ids if np.linalg.norm(before.positions[k]-center)<2.5]
            # Подграф для быстрого отбора, затем полная проверка обеих карт.
            local={k for k in near if np.linalg.norm(before.positions[k]-center)<=.68}
            boundary={b for a in local for b,_ in before.adj[a] if b not in local}
            if len(boundary)<2:
                continue
            root=min(boundary)
            reached=set()
            stack=[root]
            while stack:
                a=stack.pop()
                if a not in reached and a not in local:
                    reached.add(a)
                    stack.extend(b for b,_ in before.adj[a])
            if boundary<=reached:
                continue
            old_cut=blocked_graph(old,center,.68)
            new_cut=blocked_graph(new,center,.68)
            for target in sorted(boundary-reached):
                direct=before.through([root,target])
                path=new_cut.through([root,target])
                if direct and path and not old_cut.through([root,target]):
                    found.append(dict(name=window["name"],center=center.tolist(),radius=.68,
                                      old=join(before,direct).tolist(),xyz=join(after,path).tolist(),ids=path))
                    break
            if found and found[-1]["name"]==window["name"]:
                break
    return found


def main():
    old=read(BASE/"grid-connected.json")
    new=read(DATA/"grid-refined.json")
    net=Network(new)
    routes=[]
    for ids in net.survey(14):
        ids=ids[:len(ids)//2+1]
        diagonal=sum(np.all(abs(net.positions[a][:2]-net.positions[b][:2])>.3)
                     for a,b in zip(ids,ids[1:]) if "/" in a or "/" in b)
        if diagonal:
            routes.append(dict(ids=ids,diagonal=int(diagonal),xyz=join(net,ids).tolist()))
    write_json(OUT/"planned.json",routes)
    print([(len(r["ids"]),r["diagonal"]) for r in routes],flush=True)
    found=detours(old,new,read(HERE/"windows.json"))
    write_json(OUT/"detours.json",found)
    print([(r["name"],len(r["ids"])) for r in found])


if __name__=="__main__":
    main()
