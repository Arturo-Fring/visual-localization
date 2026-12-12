"""Проверка сохранённых графов уточнения."""
from hashlib import sha256
from pathlib import Path
import math
from combine import read, compare
from paths import BASE, DATA


def verify():
    here=Path(__file__).resolve().parent
    original=BASE/"grid-connected.json"
    baseline=read(original)
    graph=read(DATA/"grid-refined.json")
    results=read(DATA/"comparison.json")
    micro=read(DATA/"micro-results.json")
    assert baseline["scene_sha256"]==results["scene_sha256"]==micro["scene_sha256"]
    assert baseline["robot"]==results["robot"]==micro["robot"]
    assert all(graph["vertices"][k]==p for k,p in baseline["vertices"].items())
    assert graph["edges"][:len(baseline["edges"])]==baseline["edges"]
    summary,expected=compare(baseline,results["windows"])
    assert graph==expected and results["connectivity"]==summary
    for local in [*results["windows"],*micro["windows"]]:
        for run in local["runs"]:
            for edge in run["edges"]:
                assert len(edge["xyz"])>=2
                for a,b in zip(edge["xyz"],edge["xyz"][1:]):
                    assert math.dist(a[:2],b[:2])<=.080001
                    assert abs(a[2]-b[2])<=math.tan(math.radians(8))*math.dist(a[:2],b[:2])+.0120001
                if run["id"]!="yaw":
                    for k,p in zip(edge["ends"],(edge["xyz"][0],edge["xyz"][-1])):
                        assert math.dist(run["vertices"][k],p)<=.025001
    for name in ("grid-connected.json",):
        artifact=original.with_name(name)
        print(sha256(artifact.read_bytes()).hexdigest(),artifact)
    print("Сохранение исходного графа, стыковка, длины и перепады проверены.")


if __name__=="__main__":
    verify()
