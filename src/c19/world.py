"""Four reconvergent held-out route graphs. All coordinates in metres; obstacles are opaque boxes."""

from functools import lru_cache
from math import dist
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from evo.doctor import XML
from evo.agents.policy import wheels
from evo.sim.world import World, DT

maps = ["elbow", "cross", "tee", "zigzag", "ring", "branches"]


def design(name):
    if ":" in name:
        import random

        family, seed = name.split(":")
        rng = random.Random(int(seed))
        boxes, paths = design(family)
        sx, sy = rng.uniform(0.89, 1.12), rng.uniform(0.88, 1.12)
        mirror = rng.choice([-1, 1])
        shift = rng.uniform(-0.24, 0.24)

        def transform(x, y):
            return (sx * x + shift, sy * y * mirror)

        walls = []
        for left, r, b, t in boxes:
            x, y = transform(left, b)
            u, v = transform(r, t)
            walls.append((x, u, min(y, v), max(y, v)))
        return walls, [[transform(*p) for p in route] for route in paths]
    # Each route goes around the island on a different side.
    # After merging, a terminal spur or fork changes the graph degree.
    stem = name in ("key", "delta")
    fork = name in ("delta", "kite")
    x = 1.45 if stem else 0
    y, end = 1.48, x + 3.15
    walls = [
        (x + 0.91, end - 0.91, -0.64, 0.64),
        (-1.5, 7.7, 2.4, 2.6),
        (-1.5, 7.7, -2.6, -2.4),
    ]
    if stem:
        walls += [(-1.5, 0.53, 0.91, 2.4), (-1.5, 0.53, -2.4, -0.91)]
    paths = []
    for sign in [1, -1]:
        r = ([(x, 0)] if stem else []) + [(x, sign * y), (end, sign * y), (end, 0)]
        if fork:
            r.append((end + 1.55, sign * 1.1))
        elif sign == 1:
            r.append((end + 1.6, 0))
        paths.append(r)
    return walls, paths


@lru_cache(None)
def model(name):
    xml = ET.parse(XML).getroot()
    world = xml.find("worldbody")
    for g in world.findall("geom")[1:]:
        world.remove(g)
    for x, u, y, v in design(name)[0]:
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{(x + u) / 2} {(y + v) / 2} .7",
            size=f"{(u - x) / 2} {(v - y) / 2} .7",
        )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def blocked(p, q, rect, pad):
    lo, hi = 0.0, 1.0
    for a, b, lower, u in [(p[0], q[0], *rect[:2]), (p[1], q[1], *rect[2:])]:
        if max(a, b) < lower - pad or min(a, b) > u + pad:
            return False
        if a != b:
            x, y = (lower - pad - a) / (b - a), (u + pad - a) / (b - a)
            lo = max(lo, min(x, y))
            hi = min(hi, max(x, y))
            if lo > hi:
                return False
    return True


class Route(World):
    @property
    def model(self):
        return model(self.task["map"])

    def reset(self, seed, task, h):
        super().reset(seed, task, h)
        self.boxes, routes = design(task["map"])
        self.route = routes[int(task["request"] == "B")]
        self.task["corner"] = True  # inherited visitor braking along last clear heading
        self.length = 0
        return self

    def clear(self, p, q, pad=0):
        return not any(blocked(p, q, r, pad) for r in self.boxes)

    def visible(self):
        p, g = self.positions()
        return (
            self.clear(p, g)
            and dist(p, g) < 5
            and not (
                self.task["veil"] <= self.length < self.task["veil"] + 0.65
                and dist(p, g) > 1.4
            )
        )

    def step(self, action):
        p, g = self.positions()
        if self.index + 1 < len(self.route) and dist(p, self.route[self.index]) < 0.22:
            self.index += 1
        if self.edit == 1 and self.index == 0:
            action = min(action, 0.76)
        if self.edit == 2 and self.index:
            action = min(action, 0.62)
        if (self.edit == 3 and not self.index) or (self.edit == 4 and self.index):
            action = min(action, max(0, 1.6 * (1.65 - (self.obs["range"] or 3))))
        self.d.ctrl[:] = wheels(self.d.qpos, self.route[self.index], action)
        self.follow()
        collision = False
        for _ in range(10):
            mj.mj_step(self.model, self.d)
            if self.d.ncon and np.all(self.d.contact.geom != 0, axis=1).any():
                collision = True
        self.tick += 1
        q, g = self.positions()
        self.length += dist(p, q)
        gap = dist(q, g)
        self.lost = self.lost + 1 if gap > 3 else 0
        at = dist(q, self.route[-1]) <= 0.45 and self.index == len(self.route) - 1
        if collision:
            self.end = "collision"
        elif self.lost >= 40:
            self.end = "lost"
        elif at and dist(g, self.route[-1]) <= 1.25:
            self.end = "success"
        elif self.tick >= 360:
            self.end = "solo" if at else "timeout"
        return dict(t=self.tick * DT, robot=q, guest=g, applied=action)
