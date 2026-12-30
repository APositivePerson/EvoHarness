import random, sys, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from c22.bank import Route, patterns, Harness
from math import dist

nodes = dict(memory="hold", escort="feedback", turn="brake", recovery="wait")


def patch(old, code):
    seen = set()
    if type(old) != int or not 0 <= old < 16:
        raise ValueError(old)
    for line in code:
        op, key, value = line.split()
        if (
            op != "replace"
            or key in seen
            or key not in nodes
            or value not in ("base", nodes[key])
        ):
            raise ValueError(line)
        seen.add(key)
        bit = 1 << list(nodes).index(key)
        old = old & ~bit if value == "base" else old | bit
    return old


def diff(a, b):
    return [
        f"replace {k} {v if b >> i & 1 else 'base'}"
        for i, (k, v) in enumerate(nodes.items())
        if (a ^ b) >> i & 1
    ]


def task(i, j):
    s = random.Random(780000 + i)
    k = i % 4
    row = patterns[k]
    n = 4 if k == 3 else 3
    name = s.choice(row[:n] if i % 192 < 128 else row[n:])
    req = s.choice("AB")
    r = random.Random(880000 + i * 3 + j)
    return dict(
        map=f"{k}/{name}:{780000 + i}",
        target=req,
        request=req,
        pace=s.uniform(0.6, 1.2) + r.uniform(-0.05, 0.05),
        delay=s.uniform(0.08, 0.86) + r.uniform(-0.06, 0.06),
        veil=s.uniform(0.8, 4) + r.random() * 0.55,
        start=0.24 * r.random(),
        reaction=s.choice(["direct", "lag"]),
        dwell=s.randrange(32) + r.randrange(6),
    )


def run(i, j, b, mode, cb=None):
    w = Route().reset(900000 + i * 3 + j, task(i, j), Harness())
    w.mode = mode
    w.edit = 0
    last = 1.0
    blind = 0
    x = np.zeros((36, 9), np.float32)
    while not w.end:
        ob = w.observe()
        p = ob["pose"][:2]
        d = dist(p, w.route[w.index])
        r = ob["range"]
        blind = blind + 1 if r is None else 0
        estimate = r if r is not None else last if b & 1 and blind <= 15 else 2.4
        a = 1.24
        if b & 2:
            a = min(a, max(0, 1.9 * (1.85 - estimate)))
        if b & 4 and d < 0.85:
            a = min(a, 0.61)
        if b & 8 and (blind > 4 or estimate > 1.55):
            a = 0.0
        if w.tick % 10 == 0:
            x[w.tick // 10] = [
                *p,
                ob["pose"][2],
                d,
                r or 0,
                blind * 0.05,
                a,
                w.index,
                1,
            ]
        if r is not None:
            last = r
        w.step(a)
        if cb:
            cb(w)
    return x, [
        ["success", "collision", "lost", "solo", "timeout"].index(w.end),
        w.tick,
        w.extra,
    ]


def group(pair):
    path, i = pair
    xs, ys = zip(
        *(
            run(i, j, b, m)
            for j, b, m in itertools.product(range(3), range(16), ["normal", "off"])
        )
    )
    np.savez_compressed(
        path / f"{i}.npz",
        x=np.array(xs).reshape(3, 16, 2, 36, 9),
        y=np.array(ys).reshape(3, 16, 2, 3),
    )
    return i


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        for i in pool.map(
            group,
            [
                (path, i)
                for i in range(int(sys.argv[2]))
                if not (path / f"{i}.npz").exists()
            ],
        ):
            print(i, flush=True)
