"""Verify original IDs and export the variant with no changes to terrain."""

from paths import OUT, LAB
from combine import Network, labels, read, write_json
import numpy as np

old = read(OUT / "wheel-linked.json")
new = read(OUT / "wheel-local.json")
patches = read(OUT / "patches.json")
assert old["vertices"] == new["vertices"] and old["edges"] + patches == new["edges"]
before = Network(old)
after = Network(new)
c0, c1 = labels(before), labels(after)
ids = [k for k, _ in read(OUT / "wheel-report.json")["sizes"]]
expected = {
    "G07-G02": {1, 2},
    "C1-C9": {1, 9},
    "C2-C10": {2, 10},
    "C2-C6": {2, 6},
    "C5-C1": {5, 1},
}
assert {p["zone"] for p in patches} == set(expected)
for p in patches:
    a, b = p["ends"]
    assert {ids.index(c0[a]) + 1, ids.index(c0[b]) + 1} == expected[p["zone"]]
    assert c1[a] == c1[b]
    delta = np.diff(p["xyz"], axis=0)
    ds = np.linalg.norm(delta[:, :2], axis=1)
    assert ds.max() < 0.065001
    assert (abs(delta[:, 2]) <= np.tan(np.radians(27)) * ds + 0.009001).all()
    print(
        p["zone"],
        round(np.linalg.norm(delta, axis=1).sum(), 3),
        round(abs(delta[:, 2]).max(), 3),
    )
old["edges"].extend(p for p in patches if "ramp" not in p)
net = Network(old)
survey = read(LAB / ".lab/dust2/global-survey/simulation/survey.json")["nodes"]
route = net.through([net.snap(survey[k]["xyz_m"], 0.05) for k in ("G07", "G02")])
assert route
print(
    "G07-G02",
    sum(
        np.linalg.norm(np.diff(net.edges[a, b], axis=0), axis=1).sum()
        for a, b in zip(route, route[1:])
    ),
)
write_json(OUT / "wheel-dust-only.json", old)
