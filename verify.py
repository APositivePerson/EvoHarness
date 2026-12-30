"""Read-only audit of sealed training and test receipts. Python standard library only."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
ARMS = ("online", "static", "random", "no_behavior", "no_guard", "no_memory")


def sealed(z, name):
    payload = z.read(name + ".json")
    assert hashlib.sha256(payload).hexdigest() == z.read(name + ".sha256").decode(), name
    return json.loads(payload)


def improve(a, b):
    delta = sum(b["success"])-sum(a["success"])
    gain = b["utility"]-a["utility"]
    return delta > 0 or (delta == 0 and (gain > 1e-6 or
        (abs(gain) <= 1e-6 and b["soft"] > a["soft"]+1e-6)))


def probability(d):
    counts = collections.Counter({0: 1})
    for x in d:
        new = collections.Counter()
        for k, count in counts.items():
            new[k + x] += count
            new[k - x] += count
        counts = new
    return sum(v for k, v in counts.items() if abs(k) >= abs(sum(d))) / 2**len(d)


def match(path, records):
    with (EVIDENCE / path).open(encoding="utf-8", newline="") as f:
        truth = list(csv.DictReader(f))
    assert truth == [{k: str(v) for k, v in r.items()} for r in records], path
    print("PASS", path, len(truth), "rows")


def receipt(z):
    inputs = sealed(z, "gpu01/inputs")
    assert inputs == json.loads((EVIDENCE / "inputs.json").read_bytes())
    for p in (ROOT / "src").glob("rsi*/**/*.py"):
        name = str(p.relative_to(ROOT / "src").as_posix())
        assert hashlib.sha256(p.read_bytes()).hexdigest() == inputs["files"][name], name
    roots = sealed(z, "formal20/roots")
    lock = sealed(z, "gpu01/lock")
    assert len(roots) == len(lock) == 20
    for key in ("init", "model", "motion", "seed"):
        assert len({r[key] for r in roots}) == 20
    root_rows = []
    history = []
    jobs = {}
    ids = set()
    changed = 0

    def register(i, program, outcome):
        assert outcome["J"] == int(outcome["ends"] == [0, 0])
        key = i, json.dumps(program, separators=(",", ":"))
        assert jobs.setdefault(key, outcome) == outcome, key

    for s, root in enumerate(roots):
        assert z.read(f"gpu01/plan-{s}.sha256").decode() == lock[s]
        plan = sealed(z, f"gpu01/plan-{s}")
        test = sealed(z, f"gpu01/test-{s}")
        spec = plan["spec"]
        assert plan["donor"] == (s+1) % 20
        for k, panel in spec.items():
            for i in (sum(panel, []) if k in ("train", "gate") else panel):
                assert i not in ids
                ids.add(i)
        trial_sets = {}
        for arm in ("frozen", *ARMS):
            digest = root["model"]
            count = altered = episodes = 0
            if arm != "frozen":
                for g in range(1, 9):
                    x = sealed(z, f"gpu01/{s}-{arm}-{g}")
                    assert (x["root"], x["arm"], x["g"]) == (s, arm, g)
                    assert digest == x["before"]
                    assert x["source"] == (root["model"] if arm == "static" else digest)
                    assert [r["i"] for r in x["rows"]] == spec["train"][g-1]
                    assert x["validation"] == spec["gate"][g-1]
                    assert x["trials"] == 224 and len(x["loss"]) == 4
                    assert x["accepted"] == (arm == "no_guard" or
                        (not x["lost"] and improve(x["old"], x["new"])))
                    for r in x["rows"]:
                        assert len(r["trials"]) == len(r["labels"]) == 5
                        if arm == "online":
                            trial_sets[r["i"]] = set(map(json.dumps, r["trials"]))
                        if arm == "static":
                            changed += set(map(json.dumps, r["trials"])) != trial_sets[r["i"]]
                    digest = x["candidate"] if x["accepted"] else digest
                    assert digest == x["deployed"]
                    count += x["accepted"]
                    altered += x["source"] != root["model"]
                    episodes += x["trials"]
            row = dict(root=s, arm=arm, accepted=count, nonroot_collection=altered, episodes=episodes)
            t = test[arm]
            p = plan["plans"][arm]
            for k in ("natural", "old", "transfer", "probe", "post"):
                maps = spec[k if k != "post" else "probe"]
                assert len(t[k]) == len(p[k]) == len(maps)
                row[k] = sum(o["J"] for o in t[k])
                for i, pr, y in zip(maps, p[k], t[k]):
                    register(i, pr, y)
            row["gain"] = row["post"] - row["probe"]
            root_rows.append(row)
            assert len(p["history"]) == len(t["history"]) == 9
            for g, ys in enumerate(t["history"]):
                assert len(p["history"][g]) == len(ys) == len(spec["monitor"]) == len(plan["fixed"])
                for i, pool, a, y in zip(spec["monitor"], plan["fixed"], p["history"][g], ys):
                    register(i, pool[a], y)
                history.append(dict(root=s, arm=arm, g=g, success=sum(y["J"] for y in ys)))
    print("PASS 20 root manifests, 960 generation receipts,", len(ids), "distinct IDs")
    print("Paired query jobs", len(jobs), "online/static set changes", changed, "/640")
    match("roots.csv", root_rows)
    match("history.csv", history)
    totals, comparisons = [], []
    online = [r["gain"] for r in root_rows if r["arm"] == "online"]
    for arm in ("frozen", *ARMS):
        group = [r for r in root_rows if r["arm"] == arm]
        totals.append(dict(arm=arm, **{k: sum(x[k] for x in group)
                          for k in group[0] if k not in ("arm", "root")}))
        if arm != "online":
            d = [x-r["gain"] for x, r in zip(online, group)]
            comparisons.append(dict(reference=arm, delta_pp=100*sum(d)/320,
                positive=sum(x > 0 for x in d), negative=sum(x < 0 for x in d), p_raw=probability(d)))
    match("metrics.csv", totals)
    match("contrasts.csv", comparisons)
    print("Primary comparison", comparisons[0])
    return jobs


def verify():
    if not __debug__:
        raise RuntimeError("Verification needs assertions enabled")
    with zipfile.ZipFile(EVIDENCE / "records.zip") as z:
        return receipt(z)


if __name__ == "__main__":
    verify()
