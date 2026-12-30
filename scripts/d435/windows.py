"""Фиксированные окна обследования. Идентификаторы относятся к keys.json пилота."""

from base import R, load, np, out, read

root = out / "v2"
root.mkdir(mode=0o700, exist_ok=True)
sites = ["lab1", "lab2"]


def windows():
    for site, starts in [
        ("lab1", [27, 109, 180, 305, 328, 392]),
        ("lab2", [76, 158, 129, 136, 446, 543]),
    ]:
        keys = read(out / site / "keys.json")
        for j, start in enumerate(starts):
            ids = np.arange(start, start + 9)
            seq = [keys[k] for k in ids]
            assert len({n for n, _ in seq}) == 1 and all(
                "query" not in n for n, _ in seq
            )
            yield f"{site}_{j}", site, ids, seq


def image(n, i):
    with load(n, i) as f:
        return f["rgb_original"]


if __name__ == "__main__":
    np.save(root / "K.npy", R)
    for name, site, ids, seq in windows():
        print(name, ids[0], seq[0], seq[-1])
