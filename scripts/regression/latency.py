"""Живой CPU-проход Survey Lab на тех же RGB без кэша признаков."""

import json
import resource
import time

from acquire import O
from deploy import Runtime
from paired import sensors
from sensors import folder

q = sensors()[2]
pkg = folder("office") / "runtime"
t = time.perf_counter()
model = Runtime(pkg, "online")
setup = time.perf_counter() - t
log = []
for i in range(450):
    if i % 30 == 0:
        model.reset()
    tic = time.perf_counter()
    row, answers = model.step(q.rgb(i), q.K)
    ms = 1000 * (time.perf_counter() - tic)
    route = (
        "start"
        if not i % 30
        else "global"
        if row["global_search"]
        else "flow"
        if row["h"] and row["h"][0].get("flow")
        else "local"
    )
    log.append({"i": i, "route": route, "ms": ms, "h": answers.get("stream")})
(O / "live.json").write_text(
    json.dumps(
        {
            "rows": log,
            "package": sum(p.stat().st_size for p in pkg.iterdir()),
            "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "setup": setup,
        }
    )
)
