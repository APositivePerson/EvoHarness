"""Recreate paired confidence intervals and exhibit individual map-level effects."""
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from verify import ARMS, EVIDENCE, probability, sealed, verify


def compare(reference, panel, z, n):
    d = z.sum(1)
    ci = np.percentile(np.random.default_rng(330).choice(d, (50000, 20)).mean(1)*100/n, [2.5, 97.5])
    return dict(reference=reference, panel=panel, net=int(d.sum()), pp=d.mean()*100/n,
                lower=ci[0], upper=ci[1], p=probability(d.tolist()),
                positive=int((d > 0).sum()), negative=int((d < 0).sum()))


def export(name, rows):
    target = Path("results")
    target.mkdir(exist_ok=True)
    with (target / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify()
    with zipfile.ZipFile(EVIDENCE / "records.zip") as z:
        tests = [sealed(z, f"gpu01/test-{s}") for s in range(20)]
        plans = [sealed(z, f"gpu01/plan-{s}") for s in range(20)]

    def data(a, k):
        return np.array([[v["J"] for v in x[a][k]] for x in tests])

    def metric(a, k):
        return data(a, "post") - data(a, "probe") if k == "lesson" else data(a, k)

    rows = []
    for arm in ("frozen", *ARMS[1:]):
        for k in ("natural", "old", "lesson"):
            d = metric("online", k)-metric(arm, k)
            rows.append(compare(arm, k, d, d.shape[1]))
    h = np.array([[sum(v["J"] for v in ys) for ys in x["online"]["history"]] for x in tests])
    rows.append(compare("G0", "G8", (h[:, 8]-h[:, 0])[:, None], 16))
    export("paired33.csv", rows)
    with (EVIDENCE / "paired33.csv").open() as f:
        expected = list(csv.DictReader(f))
    assert len(rows) == len(expected)
    for actual, target in zip(rows, expected):
        for k in actual:
            if k in ("reference", "panel"):
                assert actual[k] == target[k]
            else:
                assert abs(actual[k] - float(target[k])) < 1e-10
    print("PASS 19 paired contrasts incl. bootstrap intervals")
    flips = []
    for s, (test, plan) in enumerate(zip(tests, plans)):
        t = test["online"]
        p = plan["plans"]["online"]
        for j, i in enumerate(plan["spec"]["probe"]):
            b, a = t["probe"][j], t["post"][j]
            if b["J"] == a["J"]:
                continue
            flips.append(dict(root=s, map_id=i, effect=a["J"]-b["J"],
                              ends_before=json.dumps(b["ends"]), ends_after=json.dumps(a["ends"]),
                              program_before=json.dumps(p["probe"][j]), program_after=json.dumps(p["post"][j])))
    export("lesson_flips.csv", flips)
    print("Online probe changes:", sum(x["effect"] > 0 for x in flips),
          "repairs,", sum(x["effect"] < 0 for x in flips), "regressions")


if __name__ == "__main__":
    main()
