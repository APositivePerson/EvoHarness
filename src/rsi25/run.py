from pathlib import Path
import os
import sys
import json
import copy
import hashlib
import numpy as np
import torch as t
from rsi23.train import encoder, gate
from rsi23.editor import tokens
from rsi23.language import ROOT
from .model import Planner, encode, context, choose, objective
from .physics import Bank

arms = (
    "full",
    "random_support",
    "greedy",
    "no_meta",
    "prediction",
    "no_credit",
    "no_guard",
    "no_entropy",
)
extra = ("random", "plain", "uniform", "frozen")
snap = (0, 3, 7, 11)


def source_model(s, device):
    m = Planner()
    m.load_state_dict(load(Path("runs/rsi24"), "full", s, 11)["model"])
    return m.to(device).eval()


def getbatch(net, bank, ids, ctx, s, arm, source):
    rows = choose(net, bank, ids, ctx, s, arm, train=True, source=source)
    labels = bank.get((r["i"], 3, p) for r in rows for p in r["trials"])
    for k, r in enumerate(rows):
        r["labels"] = labels[5 * k : 5 * k + 5]

    def a(v):
        return t.tensor(v, device=ctx[0].device)

    return (
        *ctx,
        a([[tokens(p) for p in r["trials"]] for r in rows]),
        a([r["evidence"] for r in rows]),
        a([z["u"] for z in labels]).view(-1, 5),
        a([[encode(p) for p in r["trials"][1:]] for r in rows]),
        a([[len(p) == 3 for p in r["trials"][1:]] for r in rows]),
    ), rows


def assess(net, bank, ids, ctx, s, arm):
    rows = choose(net, bank, ids, ctx, s, arm)
    return rows, bank.get((r["i"], 3, r["chosen"]) for r in rows)


def train(path, bank, s, arm, device):
    t.manual_seed(s)
    enc = encoder(s, device)
    source = source_model(s, device)
    net = copy.deepcopy(source)
    parent = ROOT
    history = []
    resume = path / f"{arm}-{s}.resume"
    first = 0
    if resume.exists():
        ck = t.load(resume, map_location=device, weights_only=True)
        first = ck["next"]
        net.load_state_dict(ck["model"])
        history, parent = ck["history"], ck["parent"]
    for g in range(first, 12):
        t.manual_seed(240000 + 100 * s + g)
        name = path / f"{arm}-{s}-{g}.pt"
        start = bank.calls
        ids = list(range(g * 24, g * 24 + 24))
        batch, rows = getbatch(
            net, bank, ids, context(bank, enc, ids, device), s, arm, source
        )
        history.append(batch)
        new = copy.deepcopy(net).train()
        opt = t.optim.AdamW(new.parameters(), lr=0.0004)
        losses = []
        for k in range(32):
            mixed = (
                batch
                if g == 0
                else tuple(t.cat([a, b]) for a, b in zip(batch, history[k % g]))
            )
            opt.zero_grad(set_to_none=True)
            loss, credit = objective(new, mixed, arm)
            loss.backward()
            t.nn.utils.clip_grad_norm_(new.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        new.eval()
        guard = list(range(288 + 12 * g, 300 + 12 * g))
        ctx = context(bank, enc, guard, device)
        before, y = assess(net, bank, guard, ctx, s, arm)
        after, z = assess(new, bank, guard, ctx, s, arm)
        verdict = gate(y, z)
        accept = g == 0 or arm == "no_guard" or verdict["pass_gate"]
        if accept:
            net = new
            parent = max(after, key=lambda r: max(r["scores"]) - r["scores"][0])[
                "chosen"
            ]
        assert bank.calls - start == 24 * 32 + 12 * 46
        info = dict(
            seed=s,
            arm=arm,
            g=g,
            accepted=accept,
            gate=verdict,
            episodes=1320,
            loss=losses[-1],
        )
        print(json.dumps(info), flush=True)
        name.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    **info,
                    history=losses,
                    credit_last=credit.tolist(),
                    train=rows,
                    old=before,
                    new=after,
                    y=y,
                    z=z,
                    parent=parent,
                )
            )
        )
        t.save(dict(model=net.state_dict(), parent=parent), name.with_suffix(".tmp"))
        os.replace(name.with_suffix(".tmp"), name)
        if g < 11:
            tmp = path / f"{arm}-{s}.progress"
            t.save(
                dict(
                    next=g + 1, history=history, model=net.state_dict(), parent=parent
                ),
                tmp,
            )
            os.replace(tmp, resume)
        else:
            resume.unlink(missing_ok=True)


def load(path, arm, s, g):
    return t.load(path / f"{arm}-{s}-{g}.pt", map_location="cpu", weights_only=True)


def verify(path, seeds):
    for s in range(seeds):
        pools = {}
        for arm in arms:
            prev = None
            for g in range(12):
                r = json.loads((path / f"{arm}-{s}-{g}.json").read_text())
                assert (r["seed"], r["arm"], r["g"], r["episodes"]) == (s, arm, g, 1320)
                assert len(r["history"]) == 32 and np.isfinite(r["history"]).all()
                assert r["accepted"] == (
                    g == 0 or arm == "no_guard" or gate(r["y"], r["z"])["pass_gate"]
                )
                assert len(r["train"]) == 24
                for row in r["train"]:
                    assert row["pool"] == pools.setdefault(row["i"], row["pool"])
                    assert (
                        len(set(row["indices"])) == 4
                        and [row["pool"][j] for j in row["indices"]]
                        == row["trials"][1:]
                    )
                current = load(path, arm, s, g)
                if not r["accepted"]:
                    assert prev["parent"] == current["parent"] and all(
                        t.equal(v, prev["model"][k])
                        for k, v in current["model"].items()
                    )
                prev = current


def commit(path, bank, seeds, device):
    with (path / "pending").open("w") as f:
        for s in range(seeds):
            enc = encoder(s, device)
            for arm in (*arms, *extra):
                for g in snap if arm in ("full", "random_support") else (11,):
                    net = Planner().to(device).eval()
                    net.load_state_dict(
                        source_model(s, device).state_dict()
                        if arm == "frozen"
                        else load(path, "full" if arm in extra else arm, s, g)["model"]
                    )
                    for h in (
                        (-1, *snap) if arm in ("full", "random_support") else (-1,)
                    ):
                        parent = ROOT if h < 0 else load(path, "full", s, h)["parent"]
                        start = bank.calls
                        for j in range(512, 704, 24):
                            ids = list(range(j, j + 24))
                            for r in choose(
                                net,
                                bank,
                                ids,
                                context(bank, enc, ids, device),
                                s,
                                arm,
                                parent,
                            ):
                                print(
                                    json.dumps(dict(**r, s=s, arm=arm, g=g, h=h)),
                                    file=f,
                                )
                        assert bank.calls - start == 192 * 22
                        print(s, arm, g, h, flush=True)
    os.replace(path / "pending", path / "decisions")
    (path / "seal").write_text(
        hashlib.sha256((path / "decisions").read_bytes()).hexdigest()
    )


def check(path, bank, device):
    enc = encoder(0, device)
    t.manual_seed(25)
    source = source_model(0, device)
    net = copy.deepcopy(source)
    ids = list(range(432, 444))
    ctx = context(bank, enc, ids, device)
    pools = {}
    for arm in arms:
        start = bank.calls
        batch, rows = getbatch(net, bank, ids, ctx, 0, arm, source)
        assert bank.calls - start == 30 * len(ids)
        for r in rows:
            assert r["pool"] == pools.setdefault(r["i"], r["pool"])
        net.train()
        net.zero_grad()
        loss, credit = objective(net, batch, arm)
        loss.backward()
        norm = sum(v.grad.abs().sum().item() for v in net.acquire.parameters())
        assert np.isfinite(norm) and (norm == 0) == (arm == "no_meta")
        assert all(t.isfinite(v.grad).all() for v in net.ar.parameters())
        net.eval()
        print(arm, loss.item(), norm, credit.abs().max().item(), flush=True)
    for arm in extra:
        r = choose(
            net, bank, ids[:2], tuple(x[:2] for x in ctx), 0, arm, rows[0]["trials"][1]
        )
        assert all(len(set(x["trials"])) == 5 for x in r)
    try:
        bank.get([(512, 3, ROOT)])
    except ValueError:
        pass
    else:
        raise AssertionError
    print("PASS", bank.calls, "logical episodes, no optimizer step")


if __name__ == "__main__":
    mode, path = sys.argv[1], Path(sys.argv[2])
    device = "cuda" if t.cuda.is_available() else "cpu"
    if mode != "check" and device != "cuda":
        raise SystemExit("CUDA required for formal run")
    bank = Bank(path, int(os.getenv("WORKERS", "6")))
    try:
        if mode == "check":
            check(path, bank, device)
        else:
            if mode != "audit" and not (path / "seal").exists():
                for s in range(5):
                    for arm in arms:
                        if not (path / f"{arm}-{s}-11.pt").exists():
                            train(path, bank, s, arm, device)
            if mode != "train":
                verify(path, 5)
                if not (path / "seal").exists():
                    commit(path, bank, 5, device)
                from .audit import audit

                audit(path, bank)
    finally:
        bank.close()
