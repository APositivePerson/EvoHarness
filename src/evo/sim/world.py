import copy
import hashlib
import random
from math import dist, atan2, cos, isfinite
import mujoco as mj
import numpy as np
from evo.doctor import XML, SIG, state
from evo.agents.policy import Harness, plan, wheels, decide
from evo.evaluation.score import outcome

MODEL = mj.MjModel.from_xml_path(str(XML))
DIGEST = hashlib.sha256(XML.read_bytes()).hexdigest()
DT = 0.05
RIGHT = XML.with_name("right.xml")
RIGHT_MODEL = mj.MjModel.from_xml_path(str(RIGHT))
RIGHT_HASH = hashlib.sha256(RIGHT.read_bytes()).hexdigest()


def clear(p, q, pad=0, edge=3.4, depth=1.0):
    # segment crossing the inner corner of the L corridor
    x, y = p
    u, v = q
    a, b = edge + pad, depth - pad
    if min(x, u) > a or max(y, v) < b:
        return True
    if (x <= a and y >= b) or (u <= a and v >= b):
        return False
    return x != u and y + (v - y) * (a - x) / (u - x) < b


from evo.sim.layout import geometry


def layout_hash(task, sign):
    return (
        geometry(sign, *task["corner"])[1]
        if "corner" in task
        else RIGHT_HASH
        if sign == -1
        else DIGEST
    )


class World:
    @property
    def model(self):
        if "corner" in self.task:
            return geometry(self.sign, *self.task["corner"])[0]
        return RIGHT_MODEL if self.sign == -1 else MODEL

    def local(self, p):
        return (p[0], p[1] * self.sign)

    def clear(self, p, q, pad=0):
        return clear(self.local(p), self.local(q), pad, *self.task.get("corner", ()))

    def reset(self, seed, task, h=Harness()):
        self.sign = -1 if task.get("layout") == "right" else 1
        self.seed = seed
        self.task = copy.deepcopy(task)
        self.cooldown = 0
        self.filtered = 0.0
        self.h = h
        self.route = [self.local(p) for p in plan(task["request"])]
        if not (
            0.55 <= task["pace"] <= 1.35
            and 0 <= task["delay"] <= 1
            and task["target"] in ["A", "B"]
        ):
            raise ValueError("outside protocol")
        self.d = mj.MjData(self.model)
        start = task.get("start", 0.0)
        if not (-1.3 if self.sign == -1 else 0) <= start <= 1:
            raise ValueError("invalid entrance")
        self.d.qpos[0] = start
        self.d.mocap_pos[0, 0] += start
        self.tick = self.lost = self.extra = self.speed = self.index = 0
        self.mode = "normal"
        self.queue = []
        self.last = None
        self.seen = -1
        self.last_range = None
        self.end = None
        return self

    def snapshot(self):
        return dict(
            xml=layout_hash(self.task, self.sign),
            version=mj.__version__,
            physics=state(self.model, self.d).tolist(),
            internal=copy.deepcopy(
                {k: v for k, v in vars(self).items() if k != "d" and k != "h"}
            ),
            h=vars(self.h).copy(),
        )

    def restore(self, s):
        if (
            s["xml"] != layout_hash(s["internal"]["task"], s["internal"].get("sign", 1))
            or s["version"] != mj.__version__
        ):
            raise ValueError("incompatible snapshot")
        self.__dict__ = copy.deepcopy(s["internal"])
        self.sign = s["internal"].get("sign", 1)
        self.h = Harness(**s["h"])
        self.d = mj.MjData(self.model)
        mj.mj_setState(self.model, self.d, np.array(s["physics"]), SIG)
        return self

    def fork(self, intervention):
        if intervention not in ["normal", "off", "pause", "occlusion"]:
            raise ValueError(intervention)
        w = World().restore(self.snapshot())
        w.mode = intervention
        return w

    def positions(self):
        return self.d.qpos[:2].tolist(), self.d.mocap_pos[0, :2].tolist()

    def visible(self):
        p, g = self.positions()
        return (
            self.clear(p, g)
            and dist(p, g) < 5
            and not (self.task.get("blackout") and 70 <= self.tick < 80)
            and not (
                self.mode == "occlusion" and self.index and p[1] * self.sign < 0.75
            )
        )

    def observe(self):
        p, g = self.positions()
        visible = (
            self.visible()
            and cos(atan2(g[1] - p[1], g[0] - p[0]) - self.d.qpos[3]) < 0.94
        )
        r = (
            dist(p, g)
            + random.Random(self.seed * 100000 + self.tick).uniform(-0.015, 0.015)
            if visible
            else None
        )
        return dict(
            id=self.tick,
            pose=p + [float(self.d.qpos[3])],
            range=r,
            visible=bool(visible),
            last_seen=self.seen,
            previous=self.last_range,
            request=self.task["request"],
        )

    def follow(self):
        p, g = self.positions()
        self.queue.append(p if self.visible() else None)
        if len(self.queue) > round(self.task["delay"] / DT):
            target = self.queue.pop(0)
            if target is not None:
                self.last = target
        goal = self.last or g
        gap = dist(g, goal)
        pace = self.task["pace"]
        bonus = min(0.65, max(0, (gap - 1) * 1.1)) if self.mode != "off" else 0
        desired = min(1.65, pace + bonus, max(0, (gap - 0.64) * 2.6))
        if self.task.get("reaction") == "lag":
            self.filtered += 0.25 * (desired - self.filtered)
            desired = min(self.filtered, max(0, (gap - 0.5) * 2.6), pace + bonus)
        if (
            self.mode == "pause" and 60 <= self.tick < 80
        ) or 46 <= self.tick < 46 + self.task.get("dwell", 0):
            desired = 0
        # Reserve stopping distance in the current direction before advancing.
        look = sum(max(0, self.speed + 0.08 - i * 0.08) * DT for i in range(22))
        if not self.clear(
            g, np.array(g) + (np.array(goal) - g) * min(1, look / max(gap, 1e-10)), 0.19
        ):
            desired = 0
        self.speed += max(-0.08, min(0.08, desired - self.speed))
        delta = (np.array(goal) - g) * (min(gap, self.speed * DT) / max(1e-12, gap))
        if "corner" in self.task and self.speed > 0:
            # If the delayed target turns into the wall, brake along the last
            # direction that had a clear stopping corridor. Keep this in snapshots.
            remaining = sum(max(0, self.speed - i * 0.08) * DT for i in range(22))
            heading = (np.array(goal) - g) / max(gap, 1e-12)
            if gap < remaining or not self.clear(g, g + remaining * heading, 0.181):
                heading = np.asarray(getattr(self, "heading", [1.0, 0.0]))
                self.brake_ticks = getattr(self, "brake_ticks", 0) + 1
                delta = heading * self.speed * DT
            self.heading = heading.tolist()
        if not self.clear(g, g + delta, 0.181):
            raise RuntimeError("insufficient braking")
        self.d.mocap_pos[0, :2] += delta
        prev = self.speed
        self.speed = float(np.linalg.norm(delta) / DT)
        if abs(self.speed - prev) > 0.08000001:
            raise RuntimeError("braking bound")
        self.extra += max(0, self.speed - pace) * DT

    def step(self, action):
        if self.end or not isfinite(action) or not 0 <= action <= 1.25:
            raise ValueError("unsafe action")
        p, g = self.positions()
        if not self.index and dist(p, self.route[0]) < 0.22:
            self.index = 1
        self.d.ctrl[:] = wheels(self.d.qpos, self.route[self.index], action)
        self.follow()
        collision = False
        for _ in range(10):
            mj.mj_step(self.model, self.d)
            if np.all(self.d.contact.geom != 0, axis=1).any():
                collision = True
        self.tick += 1
        q, g = self.positions()
        gap = dist(q, g)
        self.lost = self.lost + 1 if gap > 3 else 0
        self.end = outcome(
            self.local(q),
            self.local(g),
            self.task["target"],
            self.lost,
            self.tick,
            collision,
        )
        return dict(
            t=self.tick * DT,
            robot=q,
            guest=g,
            gap=gap,
            v=self.speed,
            base_v=dist(p, q) / DT,
            extra=self.extra,
            end=self.end,
        )

    def rollout(self):
        rows = []
        states = []
        while not self.end:
            if self.tick % self.h.interval == 0:
                self.obs = self.observe()
                self.action = decide(self.obs, self.h)
                if abs(self.obs["pose"][2]) > 0.15 and abs(self.obs["pose"][2]) < 1.45:
                    self.action = min(self.action, self.h.turn_cap)
                if not self.obs["visible"]:
                    self.cooldown = self.h.recovery
                elif getattr(self, "cooldown", 0):
                    self.action = 0.0
                    self.cooldown -= 1
                if not self.tick and hasattr(self, "initial_limit"):
                    self.action = min(self.action, self.initial_limit)
                if self.obs["visible"]:
                    self.seen = self.tick
                    self.last_range = self.obs["range"]
            rows.append(
                dict(obs=self.obs, action=self.action, **self.step(self.action))
            )
            states.append(state(self.model, self.d))
        return dict(
            ok=self.end == "success",
            reason=self.end,
            time=self.tick * DT,
            extra=self.extra,
            rows=rows,
        ), np.array(states)
