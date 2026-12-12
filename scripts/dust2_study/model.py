"""Численные функции локального аудита."""
import math
import numpy as np


def axes(yaw):
    """Базис из продольной и поперечной осей в XY."""
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]])


def footprint(half,yaw):
    """Девять проб внутри той же квадратной оболочки для заданного yaw."""
    xy=np.array([(a,b) for a in (-half,0,half) for b in (-half,0,half)])
    return xy@axes(yaw).T


def plane(xy,support):
    """Аппроксимировать локальную поверхность и вернуть угол, остаток, центр."""
    design=np.column_stack((xy,np.ones(len(xy))))
    params=np.linalg.lstsq(design,support,rcond=None)[0]
    return (math.degrees(math.atan(np.linalg.norm(params[:2]))),
            float(np.max(np.abs(design@params-support))),float(params[2]))


def limits(slope,rough,slope_max,rough_max):
    """Назвать первый превышенный независимый порог опоры."""
    if slope>slope_max:
        return "slope"
    if rough>rough_max:
        return "roughness"
    return None


def rose(diagonal):
    """Направления рёбер без повторного обхода неориентированной пары."""
    return [(1,0),(0,1),(1,1),(1,-1)] if diagonal else [(1,0),(0,1)]
