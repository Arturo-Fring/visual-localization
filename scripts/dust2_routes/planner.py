"""Поиск проездов по сертифицированным отрезкам и выделение вершин."""
from collections import defaultdict
import heapq
import math

import numpy as np


class Network:
    """Хранить полные ломаные и вес каждого перехода."""

    def __init__(self,audit):
        self.positions = {k:np.asarray(p) for k,p in audit["vertices"].items()}
        self.edges = {}
        self.adj = {k:[] for k in self.positions}
        for row in audit["edges"]:
            a,b = row["ends"]
            p = np.asarray(row["xyz"])
            if max(np.linalg.norm(p[0]-self.positions[a]),np.linalg.norm(p[-1]-self.positions[b]))>.025:
                raise ValueError(f"Расходятся концы сертифицированного отрезка {a}–{b}")
            w = float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            self.edges[a,b],self.edges[b,a] = p,p[::-1]
            self.adj[a].append((b,w))
            self.adj[b].append((a,w))
        self.ids = list(self.positions)
        self.xyz = np.array(list(self.positions.values()))

    def snap(self,point,tolerance):
        """Привязать подсказку к ближайшему проверенному центру в XYZ."""
        distances = np.linalg.norm(self.xyz-np.asarray(point),axis=1)
        idx = int(distances.argmin())
        return self.ids[idx] if distances[idx]<=tolerance else None

    def search(self,start,goal=None,penalties=None):
        """Дейкстра по существующим рёбрам, при необходимости со штрафом повторов."""
        distance,parents = {},{}
        heap = [(0.,start,"")]
        penalties = penalties or {}
        while heap:
            value,a,prev = heapq.heappop(heap)
            if a in distance:
                continue
            distance[a],parents[a] = value,prev
            if a==goal:
                break
            for b,w in self.adj[a]:
                if b not in distance:
                    heapq.heappush(heap,(value+w*penalties.get(tuple(sorted((a,b))),1.),b,a))
        return distance,parents

    @staticmethod
    def path(goal,parents):
        """Восстановить цепочку из дерева поиска."""
        if goal not in parents:
            return None
        ids=[goal]
        while parents[ids[-1]]:
            ids.append(parents[ids[-1]])
        return ids[::-1]

    def through(self,points):
        """Пройти направляющие точки по порядку либо отклонить весь маршрут."""
        result=points[:1]
        for a,b in zip(points,points[1:]):
            if a is None or b is None:
                return None
            _,p=self.search(a,b)
            path=self.path(b,p)
            if path is None:
                return None
            result.extend(path[1:])
        return result

    def survey(self,count):
        """Выбрать длинные проезды в разных компонентах с возвратами и обходами."""
        remaining=set(self.ids)
        candidates=[]
        while remaining:
            start=min(remaining)
            reach,_=self.search(start)
            remaining.difference_update(reach)
            a=max(reach,key=reach.get)
            reach,parents=self.search(a)
            b=max(reach,key=reach.get)
            if reach[b]>0:
                candidates.append((reach[b],self.path(b,parents)))
        routes=[]
        for _,forward in sorted(candidates,reverse=True)[:count]:
            penalties={tuple(sorted((a,b))):3. for a,b in zip(forward,forward[1:])}
            _,parents=self.search(forward[-1],forward[0],penalties)
            back=self.path(forward[0],parents)
            routes.append(forward+back[1:])
        return routes


def headings(xyz):
    """Получить yaw касательной в XY с ориентацией последней камеры по прибытию."""
    tangent=np.diff(np.asarray(xyz),axis=0)
    if not len(tangent):
        return np.zeros(len(xyz))
    yaw=np.arctan2(tangent[:,1],tangent[:,0])
    return np.r_[yaw,yaw[-1]]


def keyframes(xyz,distance_m,yaw_deg,forced=()):
    """Выбрать вершины по пройденному пути, yaw и подтверждённым развилкам."""
    if distance_m<=0 or not 0<yaw_deg<=180:
        raise ValueError("Недопустимый порог вершины")
    if len(xyz)<2:
        return list(range(len(xyz)))
    yaw=headings(xyz)
    travel=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    chosen=[0]
    forced=set(forced)
    for i in range(1,len(xyz)):
        delta=yaw[i]-yaw[chosen[-1]]
        turn=abs(math.atan2(math.sin(delta),math.cos(delta)))
        if travel[i]-travel[chosen[-1]]>=distance_m or turn>=math.radians(yaw_deg)-1e-10 or i in forced:
            chosen.append(i)
    if chosen[-1]!=len(xyz)-1:
        chosen.append(len(xyz)-1)
    return chosen
