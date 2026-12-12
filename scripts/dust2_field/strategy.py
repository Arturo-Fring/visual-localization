"""Жадный выбор пар ракурсов по убывающей отдаче от покрытия."""
import heapq
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from field_data import H,P,Map,METHODS,SECOND


def select(utility,base,n):
    # Верхние оценки предельного выигрыша устаревают только в сторону завышения.
    chosen=[]
    used=set()
    best=base.copy()
    scores=np.maximum(utility-base,0).sum(axis=1)
    heap=[(-float(v),i,-1) for i,v in enumerate(scores)]
    heapq.heapify(heap)
    gain=[]
    while len(chosen)<n:
        v,i,step=heapq.heappop(heap)
        if i//8 in used:continue
        if step!=len(chosen):
            delta=float(np.maximum(utility[i]-best,0).sum())
            heapq.heappush(heap,(-delta,i,len(chosen)))
        else:
            chosen.append(i)
            used.add(i//8)
            gain.append(-v)
            best=np.maximum(utility[i],best)
    return np.array(chosen),gain

def design(version,model):
    tab=np.load(P/'features.npz')
    pose=tab['centers'][:,:2]
    n=int(tab['grid'])
    budget=int(np.ceil(n/20))
    m=Map()
    region=np.load(H/'regions.npz')
    d=cKDTree(m.xyz[:,:2]).query(pose[:n])[0]
    available=np.flatnonzero((d>=.45)&(region['radius'][tuple(tab['ij'].T)]>=.3))
    probability=np.load(P/f'forecast{version}.npz')[model]
    az=tab['angles'][::4]
    prior=tab['x'][:n,::4,0].ravel()
    deficit=(1-probability[:n,::4]).ravel()
    rng=np.random.default_rng(12871)
    store={}
    for mode in METHODS:
        rows=np.arange(n,len(pose)) if mode in ('rotate','turn_cover','turn_random') else available
        at=np.repeat(rows,8)
        aim=np.tile(np.arange(8),len(rows))
        candidates=np.broadcast_to(probability[at],(len(at),32)).copy()
        candidates[np.cos(az[aim,None]-tab['angles'])>.5]=-1
        auxiliary=candidates.argmax(1)
        if mode in ('random','turn_random'):
            take=rng.choice(len(rows),budget,replace=False)*8+rng.integers(8,size=budget)
            gain=np.full(budget,np.nan)
        else:
            # 2 снимка на станцию. Второй полезен одновременно для регистрации и покрытия.
            dist=np.exp2(-cdist(pose[rows],pose[:n],'sqeuclidean')/.852**2).astype('f')
            dw=np.exp2(-(1-np.cos(tab['angles'][:,None]-az))/(1-np.cos(np.deg2rad(40)))).astype('f')
            angular=np.maximum(dw[aim*4],dw[auxiliary])
            kernel=(dist[:,None,:,None]*angular.reshape(-1,8,1,8)).reshape(len(at),-1)
            weight=np.ones_like(deficit) if mode in ('cover','turn_cover') else deficit
            kernel*=weight
            if mode=="guard":
                # Вероятность получить зарегистрированную станцию по наблюдаемым признакам Mid.
                alpha=np.load(P/"feasibility.npy")[at]
                kernel=prior*weight+alpha[:,None]*np.maximum(kernel-prior*weight,0)
            take,gain=select(kernel,prior*weight,budget)
            del kernel
        store[mode]=np.c_[at[take],aim[take]*4,auxiliary[take]].astype(int)
        store[mode+'_gain']=gain
    if SECOND:
        from field_data import BASE,D
        original=np.load(BASE/D.name/'actions.npz')
        for k in ('rotate','risk'):np.testing.assert_array_equal(original[k],store[k])
    np.savez(P/'actions.npz',**store)
    print(P,len(available),budget)

if __name__=='__main__':
    import sys
    design(int(sys.argv[1]),sys.argv[2])
