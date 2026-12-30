"""Immutable bounded rule trees. A program is (base, clause, ...)."""

import random
from rsi21.world import decode

fields = (
    "gap",
    "trend",
    "blind_ticks",
    "waypoint_distance",
    "speed",
    "gate_distance",
    "memory",
)
limits = (
    (1.05, 1.25, 1.45, 1.65, 1.85),
    (-0.15, 0, 0.1, 0.25, 0.4),
    (0, 2, 4, 8, 16),
    (0.35, 0.55, 0.85, 1.25, 1.8),
    (0.1, 0.4, 0.65, 0.9, 1.1),
    (0.5, 0.8, 1.2, 2.0, 3.0),
    (0.1, 0.25, 0.4, 0.55, 0.7),
)
ops = ("all", "any", "first")
actions = (
    "stop",
    "cap_low",
    "cap_high",
    "resume",
    "cruise",
    "follow",
    "lookahead",
    "remember",
    "forget",
    "sync",
    "track",
    "approach",
    "smooth",
)
ROOT = (49,)


def validate(p):
    if (
        type(p) is not tuple
        or not 1 <= len(p) <= 5
        or type(p[0]) is not int
        or not 0 <= p[0] < 64
    ):
        raise ValueError(p)
    for rule in p[1:]:
        if (
            type(rule) is not tuple
            or len(rule) != 4
            or not all(
                type(x) is int and 0 <= x < n for x, n in zip(rule, (70, 3, 70, 13))
            )
        ):
            raise ValueError(p)
    return p


def predicate(k):
    field = k // 10
    return fields[field], (">" if k % 2 else "<="), limits[field][k % 10 // 2]


def describe(p):
    lines = [" ".join(decode(p[0]))]
    for left, o, r, a in p[1:]:
        lines.append(f"if {ops[o]}({predicate(left)},{predicate(r)}) then {actions[a]}")
    return lines


def mutate(p, rng):
    def rule():
        return (
            rng.randrange(70),
            rng.randrange(3),
            rng.randrange(70),
            rng.randrange(13),
        )

    parts = list(p[1:])
    base = p[0]
    edit = rng.randrange(5)
    if not parts or edit == 0 and len(parts) < 4:
        parts.insert(rng.randrange(len(parts) + 1), rule())
    elif edit == 1 and len(parts) > 1:
        parts.pop(rng.randrange(len(parts)))
    elif edit == 2:
        base = rng.randrange(32) * 2 + 1
    else:
        i = rng.randrange(len(parts))
        j = rng.randrange(4)
        u = list(parts[i])
        u[j] = rule()[j]
        parts[i] = tuple(u)
    return validate((base, *parts))


def pool(parent, seed, size=64):
    rng = random.Random(str(seed))
    result = []
    seen = {parent}
    while len(result) < size:
        p = parent
        for _ in range(rng.randint(1, 6)):
            p = mutate(p, rng)
        if p not in seen:
            result.append(p)
            seen.add(p)
    return result


def execute(p, w, xy, estimate, trend, blind, d, dg, height, speed, mem):
    values = (estimate, trend, blind, d, speed, dg, mem)

    def test(k):
        return (values[k // 10] > limits[k // 10][k % 10 // 2]) == bool(k % 2)

    shortcut = False
    smooth = False
    for left, o, r, a in p[1:]:
        first = test(left)
        if not (
            (first and test(r)) if o == 0 else (first or test(r)) if o == 1 else first
        ):
            continue
        if a == 0:
            speed = 0.0
        elif a == 1:
            speed = min(speed, 0.42)
        elif a == 2:
            speed = min(speed, 0.88)
        elif a == 3:
            speed = max(speed, 0.52)
        elif a == 4:
            speed = 1.24
        elif a == 5:
            speed = max(0, min(1.24, 1.7 * (1.75 - estimate)))
        elif a == 6:
            shortcut = True
        elif a == 7:
            mem = 1.0
        elif a == 8:
            mem = 0.0
        elif a == 9:
            speed = max(0, min(1.24, 3.8 * (1.47 - estimate) - 0.5 * trend))
        elif a == 10:
            speed = max(0, min(1.24, 2.65 * (1.55 - estimate) - 0.8 * trend))
        elif a == 11:
            speed = 1.24 if estimate < 1.36 else 0.28
        elif a == 12:
            smooth = True
    # Replace only intermediate, non-gate waypoints. The final goal and
    # all world state, physics and termination conditions remain unchanged.
    j = w.index
    if smooth and 0 < j < len(w.route) - 1 and height <= -0.44:
        if not hasattr(w, "original"):
            w.original = list(w.route)
        prev, mid, nxt = w.original[j - 1 : j + 2]
        for frac in (0.75, 0.5, 0.25):
            target = tuple(
                v + frac * ((u + w2) / 2 - v) for u, v, w2 in zip(prev, mid, nxt)
            )
            if w.clear(xy, target, 0.36) and w.clear(target, nxt, 0.36):
                w.route[j] = target
                break
    # Only bypass an intermediate waypoint on a collision-free segment after retraction.
    if (
        shortcut
        and height <= -0.44
        and w.index + 1 < len(w.route)
        and w.clear(xy, w.route[w.index + 1], 0.29)
    ):
        w.index += 1
    if height > -0.44 and dg < 0.72:
        speed = 0.0
    return speed, mem * 0.95
