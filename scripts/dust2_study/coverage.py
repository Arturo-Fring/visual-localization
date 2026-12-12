"""Сравнить замкнутые ячейки в общей проекции с разделением уровней."""
from collections import Counter, defaultdict
from paths import BASE, DATA, LAB, OUT
from combine import Network, labels, read, write_json
import numpy as np


def squares(net,origin,step):
    grid={k:tuple(np.rint((p[:2]-origin)/step).astype(int)) for k,p in net.positions.items()}
    for a,(x,y) in grid.items():
        right=[b for b,_ in net.adj[a] if grid[b]==(x+1,y)]
        above=[b for b,_ in net.adj[a] if grid[b]==(x,y+1)]
        for b in right:
            for c,_ in net.adj[b]:
                if grid[c]!=(x+1,y+1):
                    continue
                for d in above:
                    if (c,d) in net.edges:
                        yield a,np.array([net.positions[k] for k in (a,b,c,d)])


def main():
    old=read(BASE/"grid-connected.json")
    before=Network(old)
    after=Network(read(DATA/"grid-refined.json"))
    origin=np.array(old["origin_xy_m"])
    groups=labels(after)
    original=labels(before)
    anchors=defaultdict(list)
    merged=defaultdict(set)
    for k,g in original.items():
        merged[groups[k]].add(g)
    control=set()
    for name,row in read(LAB/".lab/dust2/global-survey/simulation/survey.json")["nodes"].items():
        k=before.snap(row["xyz_m"],.05)
        anchors[groups[k]].append(name)
        control.add(original[k])
    cells=defaultdict(list)
    area=Counter()
    records=[]
    def add(a,p,new):
        center=p.mean(0)
        key=tuple(np.floor((center[:2]-origin)/.325).astype(int))
        if any(abs(z-center[2])<.15 for z in cells[key]):
            return
        cells[key].append(center[2])
        group=groups[a]
        area[group]+=1
        records.append(dict(group=group,new=new,xyz=p.tolist(),
                            reachable=bool(anchors[group]),prior_access=not new and original[a] in control))
    for a,p in squares(before,origin,.65):
        mid=(p+np.roll(p,-1,axis=0))/2
        for i in range(4):
            add(a,np.array([p[i],mid[i],p.mean(0),mid[i-1]]),False)
    for a,p in squares(after,origin,.325):
        add(a,p,True)
    counts=Counter(groups.values())
    order=sorted(counts,key=lambda g:(-area[g],-counts[g],g))
    components=[dict(group=g,area=area[g]*.325**2,nodes=anchors[g],vertices=counts[g],
                     old_groups=len(merged[g])) for g in order]
    result=dict(components=components,cells=records,previous=sum(not c["new"] for c in records)*.325**2,
                added=sum(c["new"] for c in records)*.325**2)
    print(result["previous"],result["added"],[(round(c["area"],1),len(c["nodes"]),c["old_groups"]) for c in components[:18]])
    write_json(OUT/"coverage.json",result)


if __name__=="__main__":
    main()
