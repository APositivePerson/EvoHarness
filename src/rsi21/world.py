"""Round two: finite typed program grammar and a timed retractable bollard."""

from c22.bank import Route, Harness
from c22.world import XML, design
from rsi2.bank import task
import xml.etree.ElementTree as ET
from functools import lru_cache
from math import dist
import random
import itertools
import numpy as np
import mujoco as mj

grammar = (
    ("cruise", "feedback", "hysteresis", "predict"),
    ("direct", "brake", "hold", "corner_sync"),
    ("fallback", "memory"),
    ("ignore", "yield"),
)
codes = list(itertools.product(*(range(len(g)) for g in grammar)))


def compile_program(tokens):
    if len(tokens) != 4:
        raise ValueError(tokens)
    return codes.index(tuple(g.index(t) for g, t in zip(grammar, tokens)))


def decode(b):
    return [g[i] for g, i in zip(grammar, codes[b])]


@lru_cache(6)
def build(name, req):
    root = ET.parse(XML).getroot()
    w = root.find("worldbody")
    for g in w.findall("geom")[1:]:
        w.remove(g)
    walls, routes = design(name)
    for x, u, y, v in walls:
        ET.SubElement(
            w,
            "geom",
            type="box",
            pos=f"{(x + u) / 2} {(y + v) / 2} .7",
            size=f"{(u - x) / 2} {(v - y) / 2} .7",
            rgba=".16 .34 .42 1",
        )
    route = routes[int(req == "B")]
    x, y = route[0]
    gate = ET.SubElement(w, "body", name="bollard", mocap="true", pos=f"{x} {y} .44")
    ET.SubElement(gate, "geom", type="cylinder", size=".115 .43", rgba=".95 .43 .06 1")
    for z in [0.15, 0.29]:
        ET.SubElement(
            gate,
            "site",
            type="cylinder",
            size=".118 .03",
            pos=f"0 0 {z}",
            rgba="1 .96 .75 1",
        )
    ET.SubElement(
        w.find("body[@name='guest']"),
        "site",
        type="sphere",
        size=".145",
        pos="0 0 .87",
        rgba=".94 .68 .48 1",
    )
    for i, (x, y) in enumerate(route):
        ET.SubElement(
            w,
            "site",
            type="cylinder",
            pos=f"{x} {y} .003",
            size=".24 .002",
            rgba=".05 .78 .59 .62",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Hall(Route):
    @property
    def model(self):
        return build(self.task["map"], self.task["request"])


def episode(i, j, b, mode, cb=None, clip=None):
    from .profile import sample

    if clip is None:
        clip = sample(i)
    pace = np.linalg.norm(np.diff(clip[7:], axis=0), axis=1) / 0.4
    # IDs >= 10000 use independent formal seeds, preserving the split and strata.
    formal = i >= 10000
    if formal:
        i -= 10000
    offset = 200000 if formal else 0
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
    w.mode = mode
    w.edit = 0
    escort, turn, memory, yielding = codes[b]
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
