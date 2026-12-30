"""Four target layouts plus six inherited physical maps. All coordinates in metres; obstacles are opaque boxes."""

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
    # rectangles: xmin,xmax,ymin,ymax
    up = (-1.5, 2.5, 0.9, 4.8)
    dn = (-1.5, 2.5, -4.8, -0.9)
    if name == "elbow":
        return [up, (-1.5, 4.6, -1.1, -0.9), (4.4, 4.6, -1, 4.8)], [
            [(3.45, 0), (3.45, y)] for y in (2.7, 4.0)
        ]
    if name in ["tee", "cross"]:
        end = (
            [(4.4, 4.6, -4.8, 4.8)]
            if name == "tee"
            else [(4.4, 7, 0.9, 4.8), (4.4, 7, -4.8, -0.9)]
        )
        return [up, dn] + end, [
            [(3.45, 0), (3.45, 3.3)],
            [(3.45, 0), (3.45, -3.3)] if name == "tee" else [(6.65, 0)],
        ]
    if name == "zigzag":
        return [
            (-1.5, 1.65, 0.85, 4),
            (3.35, 7, -1, 1.45),
            (-1.5, 3.35, -1.1, -0.9),
            (1.65, 7, 3.15, 3.35),
        ], [[(2.5, 0), (2.5, 2.3), (x, 2.3)] for x in (4.8, 5.8)]
    if name == "ring":
        return [
            (-1.5, 0.65, 0.85, 3.5),
            (-1.5, 0.65, -3.5, -0.85),
            (2.35, 4.15, -0.78, 0.78),
            (0.65, 5.95, 2.5, 2.7),
            (0.65, 5.95, -2.7, -2.5),
            (5.85, 6.05, -2.5, 2.5),
        ], [[(1.5, 0), (1.5, y), (5, y), (5, 0.34 * y)] for y in (1.65, -1.65)]
    if name == "branches":
        return [
            (-1.5, 1.6, 0.9, 3.8),
            (3.4, 4.25, 0.9, 3.8),
            (6.05, 7, 0.9, 3.8),
            (-1.5, 2.9, -3.8, -0.9),
            (4.7, 7, -3.8, -0.9),
        ], [[(x, 0), (x, 2.7)] for x in (2.5, 5.15)]
    if name == "offsetT":
        return [
            (-1.5, 2.02, 0.79, 4.8),
            (-1.5, 2.18, -4.8, -0.92),
            (3.93, 4.15, -4.8, 4.8),
        ], [[(3, 0), (3, y)] for y in (3.85, -2.75)]
    if name == "forkT":
        return [
            (-1.5, 2.85, 0.88, 4.8),
            (-1.5, 2.85, -4.8, -0.88),
            (4.72, 5, -4.8, 1.25),
            (4.72, 7, 3.15, 3.35),
        ], [[(3.8, 0), (3.8, 2.2), (5.3, 2.2)], [(3.8, 0), (3.8, -3.5)]]
    if name == "split":
        return [
            (-1.5, 1.25, 0.9, 4),
            (-1.5, 1.25, -4, -0.9),
            (3, 7, -0.72, 0.72),
            (1.25, 7, 2.55, 2.75),
            (1.25, 7, -2.55, -2.35),
        ], [[(2.1, 0), (2.1, y), (x, y)] for x, y in [(5.7, 1.65), (4.95, -1.55)]]
    if name == "stair":
        return [
            (-1.5, 1.12, 0.82, 4),
            (-1.5, 3, -1, -0.8),
            (2.92, 6.8, -0.8, 0.92),
            (1.12, 3.4, 2.68, 3),
            (5.18, 6.8, 0.92, 4.4),
        ], [[(2, 0), (2, 1.8), (4.3, 1.8), (4.3, y)] for y in (3, 3.9)]
    raise ValueError(name)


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
