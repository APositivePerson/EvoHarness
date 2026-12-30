from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import gzip
import time
import sys
import random
from c22.world import Route as BaseRoute


from math import dist
from evo.agents.policy import Harness


patterns = [
    ["offsetT", "forkT", "split", "stair"],
    ["key", "delta", "eye", "kite"],
    ["braid", "parallel", "fan", "prong"],
    [f"T{j}" for j in range(8)],
]
maps = [
    f"{k}/{row[i % len(row)]}:{220000 + i * 4 + k}"
    for i in range(8)
    for k, row in enumerate(patterns)
]


class Route(BaseRoute):
    def visible(self):
        return not getattr(self, "hidden", False) and super().visible()

    def follow(self):
        p, g = self.positions()
        x = g[0] + abs(g[1])
        gap = dist(p, g)
        event = self.task["veil"] <= x < self.task["veil"] + 2.5 and gap > 1.5
        self.streak = getattr(self, "streak", 0) + 1 if event else 0
        self.lost_view = self.streak >= 6 or (
            getattr(self, "lost_view", False) and not (gap < 1.05 and super().visible())
        )
        self.hidden = self.lost_view
        super().follow()
        self.hidden = False


def task(m, i, j):
    def draw(key):
        return random.Random(f"c22:{m}:{i}:{j}:{key}").random()

    req = "AB"[i // 8]
    return int(draw("seed") * 1e12), dict(
        map=maps[m - 54],
        target=req,
        request=req,
        pace=0.56 + 0.26 * ((i >> 2) & 1) + 0.13 * draw("pace"),
        delay=0.1 + 0.42 * ((i >> 1) & 1) + 0.23 * draw("delay"),
        veil=0.8 + 2.8 * (i & 1) + 0.7 * draw("veil"),
        start=0.3 * draw("start"),
        reaction="lag" if draw("reaction") < 0.5 else "direct",
    )


def sim(m, i, j, a):
    seed, t = task(m, i, j)

    def run(mode):
        w = Route().reset(seed, t, Harness())
        w.edit = a
        w.mode = mode
        return w.rollout()

    p = run("normal")
    n = run("off")

    def compact(x):
        return {k: x[0][k] for k in ("ok", "reason", "extra", "time")}

    row = dict(
        plus=compact(p),
        minus=compact(n),
        steps=10 * (len(p[1]) + len(n[1])),
    )
    if j < 2:
        row["seq"] = [
            [
                float(r["obs"]["visible"]),
                (r["obs"]["range"] or 0) / 3,
                r["applied"],
                r["obs"]["pose"][2] / 3.15,
                r["obs"]["pose"][0] / 6,
                r["obs"]["pose"][1] / 4,
            ]
            for r in p[0]["rows"][::4]
        ]
    return row


def job(arg):
    base, m, i, j = arg
    edits = range(5)
    vs = {a: sim(m, i, j, a) for a in edits}
    with gzip.open(base / f"{m}-{i}-{j}.gz", "wt") as f:
        json.dump(vs, f, allow_nan=False)
    return sum(r["steps"] for r in vs.values())


if __name__ == "__main__":
    base = Path(sys.argv[1])
    base.mkdir(exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        cost = 0
        for n, v in enumerate(
            pool.map(
                job,
                [
                    (base, m, i, j)
                    for m in range(54, 86)
                    for i in range(16)
                    for j in range(10)
                ],
            ),
            1,
        ):
            cost += v
            if n % 40 == 0:
                print(n, cost, round(time.monotonic() - start, 1), flush=True)
