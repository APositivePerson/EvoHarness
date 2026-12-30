from math import dist
import random
import numpy as np
from rsi21.world import Hall, Harness, codes, task
from rsi21.profile import profiles
from .language import execute, validate


def clip_for(i):
    if i < 256:
        return profiles("magni_train" if i % 8 < 4 else "thor_train")[
            128 + i // 8 * 4 + i % 4
        ]
    return profiles("ethucy_test")[512 + i - 256]


def episode(i, j, b, mode, cb=None, clip=None, geometry=False):
    from rsi21.profile import sample

    if clip is None:
        clip = sample(i) if i >= 10000 else clip_for(i)
    pace = np.linalg.norm(np.diff(clip[7:], axis=0), axis=1) / 0.4
    # IDs >= 10000 use independent formal seeds, preserving the split and strata.
    formal = i >= 10000
    if formal:
        i -= 10000
    offset = 200000 if formal else 710000
    spec = task(
        offset
        + 192 * 5000
        + (i % 256 if i < 256 else i - 256)
        + (0 if i < 256 else 192 * 10),
        0,
    )
    # Explicit split overrides the pilot modulo split.
    from c22.bank import patterns

    r = random.Random(3200000 + offset + i)
    row = patterns[i % 4]
    n = 4 if i % 4 == 3 else 3
    spec["map"] = (
        f"{i % 4}/{r.choice(row[:n] if i < 256 else row[n:])}:{3200000 + offset + i}"
    )
    q = random.Random(4500000 + offset + 5 * i + j)
    spec.update(
        pace=np.clip(spec["pace"] + q.uniform(-0.17, 0.17), 0.56, 1.33),
        delay=np.clip(spec["delay"] + q.uniform(-0.18, 0.18), 0.02, 0.98),
        dwell=q.randrange(42),
        start=0.23 * q.random(),
        veil=q.uniform(0.75, 4.5),
    )
    release = r.randrange(16, 66) + q.randrange(20)
    w = Hall().reset(5500000 + offset + 5 * i + j, spec, Harness())
    if geometry:
        return w, pace
    w.mode = mode
    w.edit = 0
    escort, turn, memory, yielding = codes[validate(b)[0]]
    mem = 0.0
    last = 1.0
    blind = 0
    waiting = False
    trend = 0.0
    x = np.zeros((36, 11), np.float32)
    while not w.end:
        # The controller never observes the future clip.
        w.task["pace"] = (
            float(min(1.35, pace[min(11, w.tick // 8)]))
            if w.tick < 96
            else float(min(1.35, np.mean(pace)))
        )
        ob = w.observe()
        p = ob["pose"][:2]
        gap = ob["range"]
        if gap is not None:
            trend = 0.75 * trend + 0.25 * (gap - last) / (0.05 * (blind + 1))
            last = gap
            blind = 0
        else:
            blind += 1
        estimate = last if not blind or memory and blind <= 15 else 2.4
        d = dist(p, w.route[w.index])
        dg = dist(p, w.route[0])
        height = 0.44 - min(1, max(0, (w.tick - release) / 12))
        w.d.mocap_pos[1, 2] = height
        a = 1.24
        if escort == 1:
            a = min(a, max(0, 1.9 * (1.85 - estimate)))
        if escort == 2:
            waiting = estimate > (1.08 if waiting else 1.55)
            if waiting:
                a = 0
        if escort == 3:
            a = min(a, max(0, 1.7 * (1.9 - estimate - 0.32 * max(0, trend))))
        if turn == 1 and d < 0.85:
            a = min(a, 0.61)
        if turn == 2 and (blind > 4 or estimate > 1.55):
            a = 0
        if turn == 3 and d < 0.95 and estimate > 1.14:
            a = min(a, 0.38)
        if yielding and dg < 0.72 and height > -0.44:
            a = 0
        if len(b) > 1:
            a, mem = execute(b, w, p, estimate, trend, blind, d, dg, height, a, mem)
        if w.tick % 10 == 0:
            x[w.tick // 10] = [
                *p,
                ob["pose"][2],
                d,
                gap or 0,
                blind * 0.05,
                a,
                w.index,
                dg,
                height,
                1,
            ]
        w.step(a)
        if cb:
            cb(w)
    return x, [
        ["success", "collision", "lost", "solo", "timeout"].index(w.end),
        w.tick,
        w.extra,
    ]
