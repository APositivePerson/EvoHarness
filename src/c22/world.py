"""Common MuJoCo physics for a mixed bank of zero to three cycles."""

from c16.world import design as tree
from c19.world import design as island
from c20.world import design as double
from c21.world import design as triple
from functools import lru_cache
from math import dist
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from evo.doctor import XML
from evo.agents.policy import wheels
from evo.sim.world import World, DT


def design(name):
    rank, key = name.split("/", 1)
    return [tree, island, double, triple][int(rank)](key)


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
