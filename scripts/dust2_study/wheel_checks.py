"""Small geometric regressions in Blender, without scene rendering."""
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.extend(os.environ.get("PYTHONPATH","").split(":"))
from wheel import segment, support, BVHTree


def mesh(quads):
    return BVHTree.FromPolygons([p for q in quads for p in q],
                                [list(range(i*4,i*4+4)) for i in range(len(quads))])


def floor(x0,x1,z0,z1):
    return [(x0,-2,z0),(x1,-2,z1),(x1,2,z1),(x0,2,z0)]


def test():
    ramp=mesh([floor(-1,1,-.4,.4)])
    a,_=support(0,0,0,ramp,ramp)
    b,_=support(.07,0,.028,ramp,ramp)
    assert a and b and segment(a,b,[("floor",ramp)]) is None
    wall=mesh([[(.1,-1,0),(.1,1,0),(.1,1,1),(.1,-1,1)]])
    assert segment(a,b,[("wall",wall)])=="wall"
    steep=mesh([floor(-1,1,-.65,.65)])
    assert support(0,0,0,steep,steep)[1]=="face"
    cliff=mesh([floor(-1,.03,0,0),floor(.03,1,-1,-1)])
    assert support(0,0,0,cliff,cliff)[1]=="support"
    flat=mesh([floor(-1,1,0,0)])
    stair=mesh([floor(-1,.03,0,0),floor(.03,1,.10,.10)])
    low,_=support(0,0,0,flat,stair)
    high,_=support(.07,0,0,flat,stair)
    assert segment(low,high,[])=="step"
    assert segment(high,low,[])=="step"
    print("wheel checks passed")


test()
