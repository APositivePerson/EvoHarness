from dataclasses import dataclass
from math import atan2, cos, sin, dist


@dataclass(frozen=True)
class Harness:
    cruise: float = 1.12
    slow_at: float = 1.95
    wait_at: float = 2.55
    feedback: bool = False
    interval: int = 4
    recovery: int = 0
    wait_first: bool = True
    turn_cap: float = 1.25

    def __post_init__(self):
        if not (
            0.65 <= self.cruise <= 1.25
            and 1.05 <= self.slow_at < self.wait_at <= 2.9
            and type(self.feedback) is bool
            and type(self.wait_first) is bool
            and type(self.interval) is int
            and self.interval in (2, 4, 6)
            and type(self.recovery) is int
            and 0 <= self.recovery <= 3
            and 0.35 <= self.turn_cap <= 1.25
        ):
            raise ValueError("invalid H")


def plan(request):
    x = {"A": 4.15, "B": 5.65}[request]
    return [(x, 0), (x, 3.15)]


def decide(o, h):
    r = o["range"]
    if r is None:
        return 0.0
    if h.feedback:
        return max(0, min(h.cruise, 1.6 * (1.65 - r)))
    if r >= h.wait_at and (h.wait_first or r >= 2.8):
        return 0.0
    return 0.5 if r >= h.slow_at else h.cruise


def wheels(q, goal, limit):
    x, y, _, a = q[:4]
    err = atan2(goal[1] - y, goal[0] - x) - a
    err = atan2(sin(err), cos(err))
    gap = dist((x, y), goal)
    v = min(limit, 2 * gap) * max(0, cos(err)) ** 4
    w = max(-2.6, min(2.6, 5 * err)) if gap > 0.08 else 0
    return [(v - 0.17 * w) * 10, (v + 0.17 * w) * 10]
