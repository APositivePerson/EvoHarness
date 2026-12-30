from math import dist


def outcome(robot, guest, target, lost, t, collision):
    def arrived(x):
        return dist(robot, (x, 3.15)) <= 0.45 and dist(guest, (x, 3.15)) <= 1.25

    x = {"A": 4.15, "B": 5.65}[target]
    if collision:
        return "collision"
    if lost >= 40:
        return "lost"
    if arrived(x):
        return "success"
    if arrived(9.8 - x):
        return "wrong"
    if t >= 360:
        return "solo" if dist(robot, (x, 3.15)) <= 0.45 else "timeout"


def metrics(pairs):
    n = len(pairs)
    c = {k: 0 for k in ["00", "01", "10", "11"]}
    for a, b in pairs:
        c[str(int(a["ok"])) + str(int(b["ok"]))] += 1
    s = c["10"] + c["11"]
    both = [p for p in pairs if all(x["ok"] for x in p)]

    def means(ps, key):
        return [sum(key(p[i]) for p in ps) / len(ps) if ps else None for i in (0, 1)]

    return dict(
        n=n,
        counts=c,
        J=c["11"] / n,
        success=means(pairs, lambda x: x["ok"]),
        delta=(c["10"] - c["01"]) / n,
        denominator=s,
        dependency=c["10"] / s if s else None,
        reverse=c["01"],
        extra_m=means(pairs, lambda x: x["extra"]),
        common_s=means(both, lambda x: x["time"]),
        penalty_s=means(pairs, lambda x: x["time"] if x["ok"] else 18),
    )
