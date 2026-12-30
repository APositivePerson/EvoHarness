"""Offline teaching run. Three full online rounds on the CPU, MAGNI only."""
import os
import tempfile
from pathlib import Path
import torch
from data33 import magni
from rsi33.audit import trial
from rsi33.core import Bank, collect, ctx, digest, fit_root, load_root, save, seal, read, choose
from rsi33.evolve import improve, learn, performance, prepare
from rsi32.scenes import labelled


def demo(out, bank):
    root = 0
    fit_root(out / "root.pt", root, False, bank)
    d, teacher, encoder = load_root(out / "root.pt", "cpu")
    spec = d["spec"]
    anchor = prepare(bank, encoder, d["rows"], "cpu")
    traces = torch.tensor([[v["behavior"] for v in r["labels"]] for r in d["rows"]])
    success = performance(teacher, anchor)["success"]
    editor = teacher
    replay = anchor
    for g in range(1, 4):
        train, gate = spec["train"][g-1], spec["gate"][g-1]
        bank.allowed = bank.reveal = set(train + gate)
        c = ctx(bank, encoder, train, "cpu")
        rows = collect(editor, bank, train, c, root)
        data = prepare(bank, encoder, rows, "cpu")
        fixed = choose(teacher, bank, gate, ctx(bank, encoder, gate, "cpu"), root, "full")
        test = prepare(bank, encoder, labelled(bank, fixed), "cpu")
        new, loss = learn(editor, teacher, data, replay, anchor, traces, 4, "online", 3300000+g)
        before, after = performance(editor, test), performance(new, test)
        lost = sum(x > y for x, y in zip(success, performance(new, anchor)["success"]))
        accepted = not lost and improve(before, after)
        deploy = new if accepted else editor
        info = dict(round=g, before=digest(editor.state_dict()), proposal=digest(new.state_dict()),
                    deployed=digest(deploy.state_dict()), train=train, gate=gate, loss=loss,
                    accepted=accepted, lost=lost, old=before, new=after, rows=rows)
        if g > 1:
            assert info["before"] == read(out / f"round-{g-1}.json")["deployed"]
        assert info["proposal"] != info["before"]
        seal(out / f"round-{g}.json", info)
        save(out / f"editor-{g}.pt", deploy.state_dict())
        print(f"G{g}  {info['before'][:10]} -> {info['proposal'][:10]}  "
              f"gate {sum(before['success'])}/3 -> {sum(after['success'])}/3  "
              f"lost {lost}  {'PROMOTE' if accepted else 'KEEP'} {info['deployed'][:10]}")
        editor = deploy
        rows.sort(key=lambda r: max(y["u"] for y in r["labels"])-r["labels"][0]["u"], reverse=True)
        past = prepare(bank, encoder, rows, "cpu")
        replay = tuple(torch.cat([v, w]) for v, w in zip(past, anchor))
    ids = spec["old"]
    bank.allowed = set(ids)
    bank.reveal = set()
    c = ctx(bank, encoder, ids, "cpu")
    locked = {name: trial(net, bank, ids, c, root) for name, net in (("G0", teacher), ("G3", editor))}
    seal(out / "plan.json", dict(ids=ids, programs=locked))
    bank.reveal = set(ids)
    tests = {}
    for name, programs in locked.items():
        tests[name] = bank.get((i, 3, p) for i, p in zip(ids, programs))
        print(name, "held-out MAGNI joint success", sum(y["J"] for y in tests[name]), "/", len(ids))
    seal(out / "audit.json", tests)
    print("Demo only. Three CPU rounds, one root. Do not pool with formal data.")


if __name__ == "__main__":
    assert __debug__, "Enable Python assertions"
    os.environ.setdefault("WORKERS", "4")
    magni()
    out = Path(tempfile.mkdtemp(prefix="demo-", dir="runs"))
    print("Evidence directory", out)
    bank = Bank(out)
    try:
        demo(out, bank)
    finally:
        bank.close()
