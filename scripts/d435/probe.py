from base import load, np

for n, lim in [("self_head3", 148), ("self_body", 899)]:
    for i in range(0, lim, 10 if lim < 150 else 30):
        with load(n, i) as f:
            d = f["depth"] * 0.001
        print(
            i,
            " ".join(
                f"{np.median(x[x > 0]):.2f}" if (x > 0).any() else "---"
                for x in [d[180:300, j : j + 60] for j in range(0, 600, 60)]
            ),
        )
