from pathlib import Path
import hashlib
import json
import sys
import os
import torch as t
import numpy as np
from .train import arms, encoder, gate
from .language import ROOT, validate, describe
from .editor import Editor, context, search
from .physics import Bank
from .bound import bound


def program(a):
    return validate((a[0], *map(tuple, a[1:])))


def commit(path, bank, seeds):
    ids = list(range(256, 320))
    with (path / "pending").open("w") as f:
        for seed in range(seeds):
            enc = encoder(seed, "cpu")

            def load(arm, g):
                return t.load(
                    path / f"{arm}-{seed}-{g}.pt", map_location="cpu", weights_only=True
                )

            parents = [ROOT] + [load("full", g)["parent"] for g in range(4)]
            for arm in (*arms, "random"):
                for gen in range(4) if arm == "full" else [3]:
                    model = Editor()
                    model.load_state_dict(
                        load("full" if arm == "random" else arm, gen)["model"]
                    )
                    for h, parent in enumerate(parents if arm == "full" else [ROOT]):
                        start = bank.calls
                        ctx = context(bank, enc, ids, "cpu")
                        rows = search(model, bank, ids, ctx, seed, parent, arm)
                        assert bank.calls - start == 22 * len(ids)
                        for row in rows:
                            row.update(
                                seed=seed,
                                arm=arm,
                                g=gen,
                                h=h - 1,
                                description=describe(row["chosen"]),
                            )
                            print(json.dumps(row), file=f)
                        print(seed, arm, gen, h - 1, flush=True)
    dest = path / "decisions.jsonl"
    os.replace(path / "pending", dest)
    (path / "seal").write_text(hashlib.sha256(dest.read_bytes()).hexdigest())


def audit(path, bank, seeds):
    data = (path / "decisions.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == (path / "seal").read_text()
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == 26 * 64 * seeds
    parents = {
        (s, g): program(json.loads((path / f"full-{s}-{g}.json").read_text())["parent"])
        for s in range(seeds)
        for g in range(4)
    }
    for row in rows:
        tried = [program(p) for p in row["trials"]]
        assert len(set(tried)) == len(tried) == 5
        assert program(row["chosen"]) == tried[np.argmax(row["scores"])]
        assert 256 <= row["i"] < 320
        if row["h"] == -1:
            assert tried[0] == ROOT
        else:
            assert tried[0] == parents[row["seed"], row["h"]]
    bank.sealed = True
    scores = {}
    with (path / "query.jsonl").open("w") as f:
        for row, z in zip(
            rows, bank.get((r["i"], 3, program(r["chosen"])) for r in rows)
        ):
            print(json.dumps({**row, "test": z}), file=f)
            a = scores.setdefault(
                (row["arm"], row["g"], row["h"]), np.full((seeds, 64), -1)
            )
            assert a[row["seed"], row["i"] - 256] == -1
            a[row["seed"], row["i"] - 256] = z["J"]
    assert len(scores) == 26 and all(a.min() >= 0 for a in scores.values())
    # Unbudgeted diagnostic cube, never used for model selection.
    oracle = np.array(
        [
            r["J"]
            for r in bank.get((i, 3, (p,)) for i in range(256, 320) for p in range(64))
        ]
    ).reshape(64, 64)
    np.save(path / "legacy-query.npy", oracle)
    limits = [bound(i, False) for i in range(256, 320)]
    (path / "bounds.json").write_text(json.dumps(limits))
    impossible = np.array([item["impossible"] for item in limits])
    assert not oracle[impossible].any() and all(
        not a[:, impossible].any() for a in scores.values()
    )
    full = scores["full", 3, -1]
    stripped = np.full_like(full, -1)
    additions = 0
    for r in rows:
        if (r["arm"], r["g"], r["h"]) == ("full", 3, -1):
            i = r["i"] - 256
            stripped[r["seed"], i] = oracle[i, r["chosen"][0]]
            additions += int(len(r["chosen"]) > 1)
    cross = np.array(
        [[scores["full", g, h].mean() for h in range(-1, 4)] for g in range(4)]
    )
    guard_only = stripped.copy()
    extended = [
        r
        for r in rows
        if (r["arm"], r["g"], r["h"]) == ("full", 3, -1) and len(r["chosen"]) > 1
    ]
    for r, z in zip(
        extended,
        bank.get((r["i"], 3, (r["chosen"][0], (0, 0, 1, 0))) for r in extended),
    ):
        guard_only[r["seed"], r["i"] - 256] = z["J"]
    np.save(path / "guard-only.npy", guard_only)
    test = {
        "guard_only": guard_only,
        "strip_rules": stripped,
        "generation0": scores["full", 0, -1],
        **{a: scores[a, 3, -1] for a in (*arms[1:], "random")},
    }
    rng = np.random.default_rng(230)
    boot = rng.integers(64, size=(20000, 64))
    compare = {}
    for name, other in test.items():
        d = full - other
        delta = d.mean(0)
        perm = rng.choice([-1, 1], size=(20000, 64)) @ delta
        compare[name] = dict(
            J=float(other.mean()),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            delta=float(delta.mean()),
            ci=np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist(),
            p=float((1 + (np.abs(perm) >= abs(delta.sum()) - 1e-10).sum()) / 20001),
        )
    floor = 0.0
    for i, r in enumerate(sorted(compare.values(), key=lambda r: r["p"])):
        floor = max(floor, min(1.0, (len(compare) - i) * r["p"]))
        r["holm"] = floor
    d = np.stack([scores["full", 3, h] - scores["full", 0, h] for h in range(4)]).mean(
        (0, 1)
    )
    result = dict(
        seeds=seeds,
        training_rollouts=seeds * len(arms) * 4 * 2080,
        audit_rollouts=len(rows) * 24,
        extra_diagnostics=8192 + 2 * additions,
        per_seed={k: (full - a).mean(1).tolist() for k, a in test.items()},
        maps=64,
        episodes_per_decision=24,
        rule_programs=additions,
        full=float(full.mean()),
        legacy_best_per_map=float(oracle.max(1).mean()),
        certified=int(impossible.sum()),
        newly_solved_maps=int(((full.max(0) > 0) & (oracle.max(1) == 0)).sum()),
        cross=cross.tolist(),
        distinct_parents=[len({parents[s, g] for g in range(4)}) for s in range(seeds)],
        by_parent={
            str(h): float((scores["full", 3, h] - scores["full", 0, h]).mean())
            for h in range(4)
        },
        inherited_delta=float(d.mean()),
        inherited_ci=np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
        compare=compare,
    )
    (path / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    ax[0].imshow(cross, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    for (g, h), v in np.ndenumerate(cross):
        ax[0].text(
            h,
            g,
            f"{100 * v:.1f}",
            ha="center",
            va="center",
            color="white" if v > 0.55 else "black",
        )
    ax[0].set(
        xticks=range(5),
        xticklabels=["Reset", "H0", "H1", "H2", "H3"],
        yticks=range(4),
        ylabel="Editor generation",
        title="Joint success (%)",
    )
    for i, (k, r) in enumerate(compare.items()):
        v = r["delta"] * 100
        ax[1].plot(np.array(r["ci"]) * 100, [i, i], color="#29548a")
        ax[1].plot(v, i, "o", color="#bb4d2c", mfc="white")
    ax[1].set(
        yticks=range(len(compare)),
        yticklabels=list(compare),
        xlabel="Full minus comparator (pp)",
        title="Map-paired 95% intervals",
    )
    ax[1].axvline(0, ls=":", color="grey")
    fig.savefig(path / "cross.png", dpi=200)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    seeds = int(sys.argv[2])
    bank = Bank(path, int(os.getenv("WORKERS", 10)))
    try:
        ledger = {}
        for seed in range(seeds):
            for arm in arms:
                logs = [
                    json.loads((path / f"{arm}-{seed}-{g}.json").read_text())
                    for g in range(4)
                ]
                prev = None
                for g, entry in enumerate(logs):
                    checkpoint = t.load(
                        path / f"{arm}-{seed}-{g}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    assert checkpoint["parent"] == program(entry["parent"])
                    verdict = gate(entry["old"], entry["new"])
                    assert verdict == entry["gate"]
                    assert entry["accepted"] == (
                        g == 0 or arm == "no_guard" or verdict["pass_gate"]
                    )
                    if not entry["accepted"]:
                        assert checkpoint["parent"] == prev["parent"]
                    expected = (
                        checkpoint["proposal"] if entry["accepted"] else prev["model"]
                    )
                    assert all(
                        t.equal(expected[k], v) for k, v in checkpoint["model"].items()
                    )
                    prev = checkpoint
                    assert (
                        entry["arm"],
                        entry["seed"],
                        entry["generation"],
                        entry["episodes"],
                        entry["updates"],
                    ) == (
                        arm,
                        seed,
                        g,
                        2080,
                        2 * (g + 1) * int(os.getenv("EPOCHS", 20)),
                    )
                    assert (path / f"{arm}-{seed}-{g}.pt").is_file()
                ledger[f"{arm}-{seed}"] = [entry["accepted"] for entry in logs]
        (path / "promotions.json").write_text(json.dumps(ledger, indent=2))
        if not (path / "seal").exists():
            commit(path, bank, seeds)
        audit(path, bank, seeds)
    finally:
        bank.close()
