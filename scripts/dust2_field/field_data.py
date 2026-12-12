"""Общие адреса, шкалы и конвенция поворота камеры. Без контрольной разметки."""
from pathlib import Path
import numpy as np
from frame import D,H,Map

ROOT=Path(".lab/dust2/field")
SITES=("mid","court","vault")
P=ROOT/D.name
RINGS=96
N_DIR=12
RUNS=8
N=RINGS*N_DIR+RUNS*150


def rotations(yaw,pitch):
    """Матрицы камера → локальная карта. Оси камеры вправо, вниз, вперёд."""
    c,s=np.cos(yaw),np.sin(yaw)
    a,b=np.cos(pitch),np.sin(pitch)
    return np.stack([np.c_[s,-c,np.zeros_like(c)],np.c_[-c*b,-s*b,-a],np.c_[c*a,s*a,-b]],axis=-1)


def field_pose():
    m=Map()
    z=np.load(H/'regions.npz')
    t=np.load(H/'terrain.npz')
    area=z['labels']>=0
    return m,area,t['floor']
