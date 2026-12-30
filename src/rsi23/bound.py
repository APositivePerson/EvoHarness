"""Upper bound for visitor displacement in off mode, independent of editor."""

from .world import episode
import json
from math import dist
from pathlib import Path


def bound(i, legacy=True):
    w, p = episode(
        10000 + i if legacy else i, 4 if legacy else 3, (49,), "off", geometry=True
    )
    record = dict(
        required=dist(w.positions()[1], w.route[-1]) - 1.25, dwell=w.task["dwell"]
    )
    speed = travel = 0.0
    for t in range(360):
        cap = (
            0
            if 46 <= t < 46 + record["dwell"]
            else min(1.35, float(p[t // 8] if t < 96 else p.mean()))
        )
        speed = max(speed - 0.08, min(speed + 0.08, cap))
        travel += speed * 0.05
    return dict(
        i=i,
        **record,
        max_distance=travel,
        impossible=bool(travel + 1e-4 < record["required"]),
    )


if __name__ == "__main__":
    out = Path("runs/rsi23-pilot")
    rows = [bound(i) for i in range(256, 320)]
    print("impossible", sum(a["impossible"] for a in rows))
    print([r["i"] for r in rows if r["impossible"]])
    (out / "bound.json").write_text(json.dumps(rows, indent=1))
